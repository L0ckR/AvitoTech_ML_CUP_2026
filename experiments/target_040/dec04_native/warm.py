"""Fine-tune a previously trained full FDX on equal-size uniform and test-like source cohorts."""
import hashlib
import json
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from avito_ranker.data.flatten import read_feeds
from avito_ranker.data.loader import load_split
from avito_ranker.metrics import ndcg_per_feed
from avito_ranker.model import Checkpoint, build_ranker
from avito_ranker.model.config import RankerConfig
from avito_ranker.paths import recipe_dir
from avito_ranker.training import train as native
from avito_ranker.training.predict import predict

from .. import validation
from ..dec04_ensemble.mixer import C, HOST, layout
from ..fdx_pilot import blend, verify
from ..fdx_pilot.large_subset import compact_subset
from ..fdx_pilot.train import write_array
from .train import CAP, MAX_FEEDS, SIZE_EDGES, POS_EDGES, DIST_EDGES, nuisance, source_loss

OUT=HOST/'dec04_native/warm-production'
PARENT=C/'fdx-pilot-all'
ARMS=('uniform','density')
LR=3e-5
SEED=1204719


def read_cohorts():
    with np.load(HOST/'dec04_shift/arms.npz') as f:
        arms={name:f[name] for name in ARMS}
    ids=np.unique(np.concatenate(list(arms.values())))
    with np.load(HOST/'dec04_shift/density.npz') as f:
        index=np.searchsorted(f['ids'],ids)
        if not np.array_equal(f['ids'][index],ids):
            raise ValueError('Selected feed missing from policy table')
        p=f['prandom'][index].astype('f4')
    if not all(len(arm)==len(np.unique(arm))==24576 for arm in arms.values()):
        raise ValueError('Unexpected cohort size')
    return {'roster':ids,'prob':p}, {k:np.searchsorted(ids,v) for k,v in arms.items()}


def train(state, view, history, device):
    table=read_feeds('train')
    panel,arms=read_cohorts()
    data=compact_subset(table,panel['roster'],view,device,history,scattered=True)
    data.set_domain_mix(panel['prob'])
    p=torch.from_numpy(panel['prob']).to(device)
    recipe=native.TrainingRecipe.read(recipe_dir()/'student_wide.toml')
    edges=[torch.tensor(e,device=device) for e in (SIZE_EDGES,POS_EDGES,DIST_EDGES)]
    record={}
    for name,ids in arms.items():
        torch.manual_seed(SEED)
        rng=np.random.default_rng(SEED)
        model=build_ranker(state).to(device)
        model.train()
        table_nuisance,fold=nuisance(table,panel,ids)
        offset=torch.from_numpy(table_nuisance).to(device)
        fold=torch.from_numpy(fold.astype('i8')).to(device)
        batches=data.plan_batches(ids,CAP,MAX_FEEDS,shuffle=True,rng=rng)
        record[name]=dict(feeds=len(ids),rows=int(data.feed_sizes[ids].sum()),steps=len(batches),
                          roster_sha256=hashlib.sha256(panel['roster'][ids].astype('<i8').tobytes()).hexdigest())
        opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01)
        for i,group in enumerate(batches):
            batch=data.gather(group,with_positions=True)
            loss=source_loss(model,batch,p,recipe,offset,fold,edges)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            if i%100==0 or i==len(batches)-1:
                if not torch.isfinite(norm).item():raise ValueError('Nonfinite gradient')
                print(name,i+1,len(batches),float(loss),flush=True)
        torch.save(model.state_dict(),OUT/f'{name}.tmp')
        (OUT/f'{name}.tmp').replace(OUT/f'{name}.pt')
    return record


def evaluate(cp,view,history,device,record,pretrain_count):
    frame,off,n,g=layout('val')
    keys=np.column_stack([frame['feed_id'].to_numpy()[g],np.load(blend.FLAT/'val/cand_item_id.npy')])
    lab=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),frame,g,keys)
    ts=frame['timestamp'].to_numpy()
    masks={'early':(ts>validation.FIT_END)&(ts<=validation.TUNE_END),'late':ts>validation.TUNE_END,'all':np.full(len(n),True)}
    official,signature=validation.organizer_scorer(C/'baseline.zip')
    pairs={}
    result=dict(earlier_pretraining_feeds=pretrain_count,additional_source_train_union=38360,lr=LR,seed=SEED,
                arms=record,scorer=signature,scores={})
    for split in ('val','test'):
        data=load_split(split,view,device,history)
        for name in ('original',*ARMS):
            if name=='original':
                pred=np.load(PARENT/f'fdx-{split}.npy')
            else:
                model=build_ranker(cp).to(device)
                model.load_state_dict(torch.load(OUT/f'{name}.pt',map_location='cpu',weights_only=True))
                pred=predict(model,data,max_candidates=CAP,max_feeds=MAX_FEEDS,tf32=True)
                write_array(OUT/f'{name}-{split}.npy',pred)
            if pred.shape!=(data.n_candidates,) or not np.isfinite(pred).all():
                raise ValueError(f'Invalid {name} predictions')
            if split=='val':
                tab=lab.select('feed_id','target').with_columns(pl.Series('score',pred))
                result['scores'][name]={key:float(official(tab.filter(mask[g]))['ndcg']) for key,mask in masks.items()}
                per=ndcg_per_feed(pred,lab['target'].to_numpy(),off,n)
                np.testing.assert_allclose(per.mean(),result['scores'][name]['all'],rtol=0,atol=1e-10)
                pairs[name]=per
                print(name,result['scores'][name],flush=True)
        del data
    u=frame['user_id'].to_numpy(); f=frame['feed_id'].to_numpy()
    for right in ('original','uniform'):
        result[f'density_minus_{right}']={k:blend.pair(pairs['density'][m],pairs[right][m],u[m],f[m]) for k,m in masks.items()}
    (OUT/'results.tmp').write_text(json.dumps(result,indent=2)+'\n')
    (OUT/'results.tmp').replace(OUT/'results.json')


def main(previous20):
    global OUT,PARENT
    if previous20:
        PARENT=C/'fdx-20pct'
        OUT=HOST/'dec04_native/warm-previous20'
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'results.json').is_file():return
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    state=torch.load(PARENT/'fdx.pt',map_location='cpu',weights_only=True)
    config=RankerConfig.from_dict(state['config'])
    cp=Checkpoint(config,state['model'])
    device=torch.device('cuda')
    done=OUT/'trained.json'
    if done.is_file():
        record=json.loads(done.read_text())
    else:
        record=train(cp,config.view,state['max_history'],device)
        done.write_text(json.dumps(record,indent=2)+'\n')
    torch.cuda.empty_cache()
    evaluate(cp,config.view,state['max_history'],device,record,state['run']['feeds'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--previous20',action='store_true')
    main(parser.parse_args().previous20)
