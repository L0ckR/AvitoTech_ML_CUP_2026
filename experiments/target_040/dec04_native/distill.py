"""Train one student on the union of bounded arms using click and soft-label supervision."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds
from avito_ranker.model import Ranker, Checkpoint, build_ranker
from avito_ranker.model.config import RankerConfig
from avito_ranker.model.inputs import InputView
from avito_ranker.paths import recipe_dir
from avito_ranker.training import train as native
from avito_ranker.training.predict import predict
from ..fdx_pilot.large_subset import compact_subset
from ..fdx_pilot.train import write_array
from ..dec04_neural.archive_model import ArchiveRanker
from ..dec04_neural import density as e125_density
from ..dec04_bounded_features import covis_inputs
from . import warm_covis
from .panel import OUT
from .train import experiment,MAX_FEEDS,CAP,HISTORY

def rich_checkpoint(folder):
    """Choose one of the exported weights using only the early chronological wave."""
    selection=folder/'teacher-choice.json'
    if selection.is_file():
        return json.loads(selection.read_text())['checkpoint']
    variants=json.loads((folder/'source.json').read_text())['variants']
    return max(('early','swa','source'),key=lambda tag:variants[tag]['early'])

def produce(data,folder,device,teacher_in_sample,ids,extra,meta,random_prob,*,fixed_recipe=None):
    from ..dec05_soft_targets.aggregate import iter_logits
    from ..dec05_soft_targets.extra import choose_extra_recipe
    n=data.feed_sizes
    roster_sha=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()
    members,weights=[],[]
    names={'exam':OUT/'exam-adapted/early.pt','uniform':OUT/'panel-density160/covis/exam-uniform/early.pt',
           'density':OUT/'panel-density160/covis/exam-adapted/early.pt',
           'e125':Path('.cache/target040/dec04_neural/e125-checkpoints/selected.pt'),
           'e125_covis':Path('.cache/target040/dec04_neural/e125-density/density-covis/selected.pt'),
           'native_covis':warm_covis.OUT/'covis.pt'}
    receipt={}
    for name in ('density','uniform'):
        folder_member=names[name].parent
        names[name]=folder_member/(rich_checkpoint(folder_member)+'.pt')
    original_inputs,original_view=data.inputs,data.view
    rich=None
    for name,file in names.items():
        with file.open('rb') as stream:receipt[name]=hashlib.file_digest(stream,'sha256').hexdigest()
        # A teacher receives more weight on examples outside its supervised source arm.
        weights.append(np.where(teacher_in_sample[name],.5,1.).astype('f4') if name in teacher_in_sample
                       else np.full(len(n),.75,'f4'))
        path=folder/f'{name}-{roster_sha[:12]}-{receipt[name][:12]}.npy'
        if path.is_file():
            saved=np.load(path,mmap_mode='r')
            if saved.shape!=(data.n_candidates,) or saved.dtype!=np.float32:
                raise ValueError(f'Invalid stored prediction for {name}')
            members.append(saved)
            continue
        state=torch.load(file,map_location='cpu',weights_only=True)
        if name in ('uniform','density'):
            if rich is None:
                covis_inputs.attach('train',data,original_view,ids)
                rich=data.inputs,data.view
            data.inputs,data.view=rich
        else:
            data.inputs,data.view=original_inputs,original_view
        if name in ('e125','e125_covis'):
            member=ArchiveRanker().to(device)
            if name=='e125_covis':
                e125_density.attach_adapter(member)
                e125_density.insert_covis('train',ids,data,host=True)
            member.load_state_dict(state)
        elif name=='native_covis':
            parent=torch.load(names['exam'],map_location='cpu',weights_only=True)
            initial=Checkpoint(RankerConfig.from_dict(parent['config']),parent['model'])
            member=build_ranker(initial,n_finetune_extras=16).to(device)
            member.load_state_dict(state)
            warm_covis.inputs('train',data,ids,host=True)
        else:
            cfg=RankerConfig.from_dict(state['config'])
            if cfg.view!=data.view:raise ValueError(f'Input view mismatch for {name}')
            member=Ranker(cfg).to(device)
            member.load_state_dict(state['model'])
        if data.device==device:
            val=predict(member,data,max_candidates=CAP,max_feeds=MAX_FEEDS,tf32=True)
        else:
            from ..dec05_native_ft.run import score as predict_from_host
            val=predict_from_host(member,data)
        data.finetune_extras=None
        if val.shape!=(data.n_candidates,) or not np.isfinite(val).all():raise ValueError(f'Invalid teacher {name}')
        write_array(path,val.astype('f4',copy=False))
        members.append(np.load(path,mmap_mode='r'))
        del member,val
        print('inference',name,flush=True)
    data.inputs,data.view=original_inputs,original_view
    weights=np.stack(weights)
    offsets=np.r_[data.candidate_offsets,data.n_candidates]
    if fixed_recipe is None:
        selection=choose_extra_recipe(dict(zip(names,members,strict=True)),offsets,data.targets,data.user_ids,
            meta['feed_id'].to_numpy()[ids],meta['timestamp'].to_numpy()[ids],random_prob,
            eligible=extra,weights=weights)
        (folder/'soft-target-validation.json').write_text(json.dumps(selection,indent=2,allow_nan=False)+'\n')
        rule=selection['recipe']
    else:
        rule=fixed_recipe
    receipt['aggregation']=dict(form=rule['form'],temperature=rule['temperature'],
                                choice='source calibration on extra slates' if fixed_recipe is None else 'fixed previous source calibration',members=list(names))
    total=np.empty(data.n_candidates,dtype='f4')
    for rows, block in iter_logits(members,n,rule,weights=weights):
        total[rows]=block
    if not np.isfinite(total).all():raise ValueError('Nonfinite teacher logits')
    write_array(folder/'teacher.npy',total)
    return total,receipt

def main():
    device=torch.device('cuda')
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    with np.load(OUT/'panel-context-gaps.npz') as p:
        allids=p['roster']
        uniform,adapted=allids[p['uniform']],allids[p['adapted']]
        seen=np.union1d(p['uniform'],p['adapted'])
        with np.load(OUT/'panel-density160.npz') as density_panel:
            if not np.array_equal(density_panel['roster'],allids):raise ValueError('Different source roster')
            density_rel=density_panel['adapted']
            density=allids[density_rel]
        seen=np.union1d(seen,density_rel)
        # Fresh source labels from other common-panel feeds test transfer away from the three native teachers.
        meta=read_feeds('train')
        all_users=meta['user_id'].to_numpy()
        users=all_users[allids]
        cohort,source_arms=warm_covis.read_cohorts()
        covis_seen=np.union1d(adapted,cohort['roster'][source_arms['density']])
        native_seen=np.union1d(allids[seen],covis_seen)
        banned=np.concatenate([all_users[native_seen],*(read_feeds(s)['user_id'].to_numpy() for s in ('val','test'))])
        remain=np.flatnonzero(~np.isin(users,banned[banned>0]) & ~np.isin(allids,native_seen))
        rng=np.random.default_rng(9217)
        shift=OUT.parent/'dec04_shift/density.npz'
        with np.load(shift) as pool:
            match=np.searchsorted(pool['ids'],allids[remain])
            if not np.array_equal(pool['ids'][match],allids[remain]):
                raise ValueError('Density odds missing for eligible new source feeds')
            weighted=np.clip(pool['ratio'][match].astype('f8'),.05,20.)
        fresh=rng.choice(remain,65536,replace=False,p=weighted/weighted.sum())
        joint=np.union1d(seen,fresh)
        ids=allids[joint];prob=p['prob'][joint]
        count=len(p['roster'])
    assert count==630241 and np.unique(ids).size==len(ids)
    recipe=native.TrainingRecipe.read(recipe_dir()/'student_wide.toml')
    view=InputView(tuple(c for c in recipe.model.view.columns if c.file.startswith('ctx_')))
    config=replace(recipe.model,view=view,d_model=192)
    data=compact_subset(meta,ids,view,device,HISTORY,scattered=True)
    folder=OUT/'distilled';folder.mkdir(exist_ok=True,parents=True)
    write_array(folder/'source-fidx.npy',ids)
    # The source split has no domain mix while producing the teachers' random-order forecasts.
    if data.domain_mix is not None:raise ValueError('Expected random-domain inference')
    total,receipt=produce(data,folder,device,{"exam":np.isin(ids,adapted),"uniform":np.isin(ids,uniform),
        "density":np.isin(ids,density),"native_covis":np.isin(ids,covis_seen)},ids,np.isin(joint,fresh),meta,prob)
    sha=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()
    receipt.update(teacher_source_feeds=len(ids),fidx=sha,fresh_feeds=len(fresh),fresh_selection='clip cross-fitted test/train density odds to [0.05,20]',member_weights='1 per held-out native, .5 per in-sample native, .75 for each E125')
    receipt.update(eligible_before_extra_draw=len(remain),
                   extra_native_holdout='No shared feeds or known buyers with the four native FDX teachers or official evaluation buyers. Both E125 source backbones saw the common train roster.')
    from ..dec04_bounded_features.covis_inputs import attach as attach_covis
    from ..dec04_bounded_features.covis import OUT as covis_out
    attach_covis('train',data,view,ids)
    receipt['bounded_covis_train']=json.loads((covis_out/'train.json').read_text())
    config=replace(config,view=data.view)
    (folder/'teachers.json').write_text(json.dumps(receipt,indent=2)+'\n')
    panel=dict(roster=ids,prob=prob,adapted=np.arange(len(ids)),policy_fit_roster=count)
    experiment('exam-student',data,meta,panel,data.view,config,recipe,5,device,7321,folder,view,
               soft=torch.from_numpy(total).to(device),teacher_record=receipt)

if __name__=='__main__':main()
