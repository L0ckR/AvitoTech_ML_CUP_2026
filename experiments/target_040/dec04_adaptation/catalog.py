"""Cross-fit the original FDX backbone with catalog properties, priors and source-only rankers."""
import argparse
import json
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import polars as pl
import torch

from avito_ranker.data.flatten import rows_of_feeds
from avito_ranker.data.loader import load_split
from avito_ranker.model import Checkpoint
from avito_ranker.model.config import RankerConfig
from avito_ranker.training import finetune
from avito_ranker.training.predict import predict, tf32_matmul
from avito_ranker.metrics import ndcg_per_feed

from .. import validation
from ..fdx_pilot import blend, verify
from ..fdx_pilot.adapt import temporal_split
from ..dec04_ensemble.mixer import C, HOST, layout
from ..dec04_bounded_features.priors import COLS
from ..dec04_catalog.market import NAMES as MARKET
from ..dec04_adaptation.fit import attach
from ..fdx_pilot.train import write_array

OUT=HOST/'dec04_adaptation/full-catalog'
SRC=C/'fdx-pilot-all'


def features(s):
    folder=HOST/'dec04_catalog'
    with (folder/f'{s}-coverage.json').open() as f:names=json.load(f)['features']
    mats=[np.load(folder/f'{s}-features.npy',mmap_mode='r'),np.load(folder/f'market-{s}.npy',mmap_mode='r'),
          np.load(HOST/f'dec04_bounded_features/{s}-priors.npy',mmap_mode='r')]
    cols=[*names,*MARKET,*COLS]
    # All teacher features are trained independently of the official validation clicks.
    t,off,n,g=layout(s)
    for name,p in [('fdx',SRC/f'fdx-{s}.npy'),('teacher_a',SRC/f'baseline-{s}.npy'),('teacher_b',SRC/f'teacher-{s}.npy'),
                   ('e125',C/f'dec04_neural/e125-checkpoints/source-{s}.npy'),
                   ('external_surrogate',HOST/f'dec04_token_distill/independent-{s}.npy')]:
        x=np.load(p).astype('f8')
        x-=(np.add.reduceat(x,off)/n)[g]
        x/=np.sqrt(np.add.reduceat(x*x,off)/n).clip(1e-5)[g]
        mats.append(x.clip(-6,6).astype('f4'))
        cols.append(name)
    m=np.column_stack(mats)
    if m.shape!=(len(g),len(cols)) or not np.isfinite(m).all():raise ValueError('Invalid adapter features')
    return m,cols


def main(stage,device):
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    raw=torch.load(SRC/'fdx.pt',map_location='cpu',weights_only=True)
    cp=Checkpoint(RankerConfig.from_dict(raw['config']),raw['model'])
    val,test=[load_split(s,cp.config.view,device,raw['max_history']) for s in ('val','test')]
    (x,cols),(xt,c2)=[features(s) for s in ('val','test')]
    if cols!=c2:raise ValueError('Mismatched features')
    table,early_fit,waves=temporal_split()
    folds=finetune.user_folds(val.user_ids,5)
    finetune.check_folds(val.user_ids,folds)
    earlier=np.flatnonzero(waves['early']|waves['late'])
    splits=[('temporal',early_fit,earlier)] if stage=='temporal' else [(f'fold{i}',*pair) for i,pair in enumerate(folds)]
    recipe=replace(finetune.load_finetune_recipe(),epochs=2,seeds=1,warmup_steps=12)
    base=np.load(SRC/'fdx-val.npy')
    out=base.copy() if stage=='temporal' else np.full(len(base),np.nan,dtype='f4')
    test_pred=np.zeros(test.n_candidates,'f4')
    f,off,n,g=layout('val')
    keys=np.column_stack([f['feed_id'].to_numpy()[g],np.load(blend.FLAT/'val/cand_item_id.npy')])
    lab=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),f,g,keys)
    official,signature=validation.organizer_scorer(C/'baseline.zip')
    rec=dict(columns=cols,epochs=recipe.epochs,scorer=signature,folds=[],metrics={},training='full FDX with frozen source-only input forecasts')
    for i,(tag,tr,he) in enumerate(splits):
        tr=tr[~np.isin(val.user_ids[tr],test.user_ids[test.user_ids>0])]
        if np.intersect1d(val.user_ids[tr][val.user_ids[tr]>0],val.user_ids[he]).size:raise ValueError('Buyer overlap')
        with tf32_matmul(True):
            attach(val,test,(x,xt),tr)
            model=finetune.train_fold_model(cp,val,tr,9220+i,recipe)
            p=predict(model,val,he,max_candidates=4096,max_feeds=64,tf32=True)
            test_pred+=predict(model,test,max_candidates=4096,max_feeds=64,tf32=True)/len(splits)
        ix=rows_of_feeds(off[he],n[he])
        out[ix]=p[ix]
        rec['folds'].append(dict(name=tag,train=len(tr),held=len(he)))
        print(tag,flush=True)
    if not np.isfinite(out).all() or not np.isfinite(test_pred).all():raise ValueError('Missing predictions')
    write_array(OUT/f'{stage}-val.npy',out);write_array(OUT/f'{stage}-test.npy',test_pred)
    yy=lab['target'].to_numpy()
    a=ndcg_per_feed(out,yy,off,n);b=ndcg_per_feed(base,yy,off,n)
    frame=lab.select('feed_id','target').with_columns(pl.Series('score',out))
    masks={'early':waves['early'],'late':waves['late']}
    if stage=='oof':masks['all']=np.full(len(n),True)
    rec['paired']={}
    for key,m in masks.items():
        rec['metrics'][key]=float(official(frame.filter(m[g]))['ndcg'])
        rec['paired'][key]=blend.pair(a[m],b[m],val.user_ids[m],f['feed_id'].to_numpy()[m])
    if stage=='oof':
        t,_,_,tg=layout('test')
        tk=np.column_stack([t['feed_id'].to_numpy()[tg],np.load(blend.FLAT/'test/cand_item_id.npy')])
        rec['file']=blend.serialize_submission(OUT/'submission.parquet',test_pred,tk,blend.TEMPLATE)
    (OUT/f'{stage}.json').write_text(json.dumps(rec,indent=2)+'\n')
    print(stage,rec['metrics'],flush=True)

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('stage',choices=('temporal','oof'));args.add_argument('--device',default='cpu')
    a=args.parse_args();main(a.stage,a.device)
