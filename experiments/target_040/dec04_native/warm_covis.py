"""Measure bounded popularity and co-visit inputs in a matched native FDX fine-tune."""
import hashlib
import json
from types import SimpleNamespace
import numpy as np
import polars as pl
import torch

from avito_ranker.data.flatten import read_feeds
from avito_ranker.data.loader import load_split
from avito_ranker.model import Checkpoint,build_ranker
from avito_ranker.model.config import RankerConfig
from avito_ranker.metrics import ndcg_per_feed
from avito_ranker.paths import recipe_dir
from avito_ranker.training import train as native
from avito_ranker.training.predict import predict

from .. import validation
from ..fdx_pilot import blend, verify
from ..fdx_pilot.large_subset import compact_subset
from ..fdx_pilot.train import write_array
from ..dec04_ensemble.mixer import C,HOST,layout
from ..dec04_bounded_features.covis import OUT as COVIS
from .train import CAP,MAX_FEEDS,POS_EDGES,DIST_EDGES,SIZE_EDGES,nuisance,source_loss
from .warm import SEED,read_cohorts

OUT=HOST/'dec04_native/warm-covis'
SRC=HOST/'dec04_native/exam-adapted'


def inputs(split,data,ids,*,host=False):
    with np.load(COVIS/f'{split}-roster.npz') as s:
        if ids is None:ids=np.arange(data.n_feeds)
        loc=np.searchsorted(s['ids'],ids)
        if not np.array_equal(s['ids'][loc],ids):raise ValueError('Missing source or evaluation feed')
        off=s['off'][loc];n=s['off'][loc+1]-off
    if not np.array_equal(n,data.feed_sizes):raise ValueError('Mismatched slate lengths')
    raw=np.load(COVIS/f'{split}.npy',mmap_mode='r')
    a=np.empty((data.n_candidates,16),'f4')
    for j in range(0,len(n),512):
        sl=slice(j,j+512);m=n[sl];starts=m.cumsum()-m;g=np.repeat(np.arange(len(m)),m)
        r=np.arange(m.sum())+(off[sl]-starts)[g]
        z=np.log1p(raw[r])
        norm=z-(np.add.reduceat(z,starts,axis=0)/m[:,None])[g]
        norm/=np.sqrt(np.add.reduceat(norm*norm,starts,axis=0)/m[:,None]).clip(.1)[g]
        begin=data.candidate_offsets[j]
        a[begin:begin+len(r)]=np.column_stack([z*.5,np.clip(norm,-5,5)])
    if host:
        from ..fdx16p20.encoder_memory import HostArray
        data.finetune_extras=HostArray(a,data.device)
    else:
        data.finetune_extras=torch.from_numpy(a).to(data.device)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    if (OUT/'results.json').is_file():return
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    device=torch.device('cuda')
    source=torch.load(SRC/'early.pt',map_location='cpu',weights_only=True)
    cfg=RankerConfig.from_dict(source['config'])
    cp=Checkpoint(cfg,source['model'])
    history=source['record']['history']
    all_panel,arms=read_cohorts()
    rel=arms['density']; ids=all_panel['roster'][rel];prob=all_panel['prob'][rel]
    panel=dict(roster=ids,prob=prob)
    meta=read_feeds('train'); data=compact_subset(meta,ids,cfg.view,device,history,scattered=True)
    inputs('train',data,ids)
    data.set_domain_mix(prob)
    idx=np.arange(len(ids))
    table,fold=nuisance(meta,panel,idx)
    offset=torch.from_numpy(table).to(device);fold=torch.from_numpy(fold.astype('i8')).to(device)
    p=torch.from_numpy(prob).to(device)
    edges=[torch.tensor(x,device=device) for x in (SIZE_EDGES,POS_EDGES,DIST_EDGES)]
    recipe=native.TrainingRecipe.read(recipe_dir()/'student_wide.toml')
    report=dict(new_training_feeds=len(idx),initial_feeds=source['record']['source_train_feeds'],
                initial_name='early-selected FDX from the position-corrected source cohort',
                fidx_sha256=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest(),lr=3e-5,extra_lr=3e-4,scores={})
    for name in ('control','covis'):
        torch.manual_seed(SEED)
        model=build_ranker(cp,n_finetune_extras=16 if name=='covis' else 0).to(device)
        model.train()
        parameters=[dict(params=[v for k,v in model.named_parameters() if not k.startswith('finetune_mlp.')],lr=3e-5)]
        if name=='covis':parameters.append(dict(params=model.finetune_mlp.parameters(),lr=3e-4))
        opt=torch.optim.AdamW(parameters,weight_decay=.01)
        torch.manual_seed(SEED)
        batches=data.plan_batches(idx,CAP,MAX_FEEDS,True,np.random.default_rng(SEED))
        for i,group in enumerate(batches):
            b=data.gather(group,with_positions=True)
            loss=source_loss(model,b,p,recipe,offset,fold,edges)
            opt.zero_grad(set_to_none=True);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            if i%100==0 or i+1==len(batches):
                if not torch.isfinite(norm).item():raise ValueError('Nonfinite gradient')
                print(name,i+1,len(batches),float(loss.detach()),flush=True)
        torch.save(model.state_dict(),OUT/f'{name}.pt')
    del data,model,opt,b,loss
    torch.cuda.empty_cache()
    frame,off,n,g=layout('val')
    keys=np.column_stack([frame['feed_id'].to_numpy()[g],np.load(blend.FLAT/'val/cand_item_id.npy')])
    lab=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),frame,g,keys)
    official,report['organizer']=validation.organizer_scorer(C/'baseline.zip')
    times=frame['timestamp'].to_numpy()
    masks={'all':np.full(len(n),True),'early':(times>validation.FIT_END)&(times<=validation.TUNE_END),'late':times>validation.TUNE_END}
    per={}
    for split in ('val','test'):
        ev=load_split(split,cfg.view,device,history)
        inputs(split,ev,None)
        for name in ('base','control','covis'):
            if name=='base':
                a=np.load(SRC/f'early-{split}.npy')
            else:
                model=build_ranker(cp,n_finetune_extras=16 if name=='covis' else 0).to(device)
                model.load_state_dict(torch.load(OUT/f'{name}.pt',map_location='cpu',weights_only=True))
                a=predict(model,ev,max_candidates=CAP,max_feeds=MAX_FEEDS,tf32=True)
                write_array(OUT/f'{name}-{split}.npy',a)
            if a.shape!=(ev.n_candidates,) or not np.isfinite(a).all():raise ValueError('Invalid prediction')
            if split=='val':
                tab=lab.select('feed_id','target').with_columns(pl.Series('score',a))
                per[name]=ndcg_per_feed(a,ev.targets,off,n)
                report['scores'][name]={key:float(official(tab.filter(m[g]))['ndcg']) for key,m in masks.items()}
        del ev
    report['rich_minus_control']={key:blend.pair(per['covis'][m],per['control'][m],frame['user_id'].to_numpy()[m],frame['feed_id'].to_numpy()[m]) for key,m in masks.items()}
    (OUT/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['scores'],flush=True)

if __name__=='__main__':main()
