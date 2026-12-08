"""Fit matched click models with chronological item statistics and bounded graph factors."""
import argparse
import json
from types import SimpleNamespace
import lightgbm as lgb
import numpy as np
import polars as pl
from .collect import OUT
from ..dec04_signal.collaborative import DISK
from ..dec04_ensemble.mixer import layout, C
from ..dec04_exposure import fit
from ..dec04_terminal.run import conditional,PARAMS
from ..dec04_terminal.scale import OUT as TERMINAL
from ..fdx_pilot import verify, blend
from .. import validation
from avito_ranker.metrics import ndcg_per_feed

SIZE=131072
ROUNDS=(96,240,450)

def extra(split,which,rows=slice(None)):
    features=[]
    if which in ('priors','both','cold','disjoint'):
        features.append(np.load(OUT/f'{split}-priors.npy',mmap_mode='r')[rows])
    if which in ('graph','both','cold','disjoint'):
        path=OUT/'train-graph.npy' if split=='train' else DISK/f'{split}-graph.npy'
        if which=='disjoint':path=OUT/'disjoint'/f'{split}-graph.npy'
        a=np.load(path,mmap_mode='r')[rows]
        features.append(a[:,3:12] if which=='cold' else a)
    return np.column_stack(features).astype('f4')

def train(which):
    area=TERMINAL/str(SIZE)
    selected=np.load(area/'selected-rows.npy')
    tab=pl.read_parquet(blend.FLAT/'train/feeds.parquet')
    co=tab['cand_off'].to_numpy()
    fidx=np.searchsorted(co,selected,side='right')-1
    with np.load(OUT/'roster.npz') as membership:
        rel=np.searchsorted(membership['ids'],fidx)
        if not np.array_equal(membership['ids'][rel],fidx):
            raise ValueError('Missing source candidate features')
        ix=membership['starts'][rel]+(selected-co[fidx])
    xs=fit.prepare_x(np.load(area/'input.npy',mmap_mode='r'),json.loads((fit.OUT/'train/info.json').read_text()))
    x=np.column_stack([xs,extra('train',which,ix)])
    with np.load(area/'hybrid-groups.npz') as g:
        ds=lgb.Dataset(x[g['indices']],label=g['y'],weight=np.repeat(g['w'],g['sizes']),group=g['sizes'])
    m=lgb.train(dict(PARAMS,objective=conditional,num_threads=2),ds,num_boost_round=max(ROUNDS))
    m.save_model(str(OUT/f'{which}.lgb'))

def predict(which):
    model=lgb.Booster(model_file=str(OUT/f'{which}.lgb'))
    meta,co,n,g=layout('val')
    x,info,r=fit.matrix('val')
    xs=np.column_stack([fit.prepare_x(x,info),extra('val',which)])
    t=meta['timestamp'].to_numpy()
    early=(t>validation.FIT_END)&(t<=validation.TUNE_END)
    late=t>validation.TUNE_END
    labels=r['labels']
    report={}
    for step in ROUNDS:
        p=model.predict(xs[early[g]],num_iteration=step,num_threads=2)
        en=n[early]
        report[step]=float(ndcg_per_feed(p,labels[early[g]],en.cumsum()-en,en).mean())
    step=max(report,key=report.get)
    p=model.predict(xs,num_iteration=step,num_threads=2).astype('f4')
    assert np.isfinite(p).all()
    np.save(OUT/f'{which}-val.npy',p)
    official,sig=validation.organizer_scorer(C/'baseline.zip')
    keys=np.column_stack([meta['feed_id'].to_numpy()[g],np.load(blend.FLAT/'val/cand_item_id.npy')])
    lab=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),meta,g,keys)
    scored=lab.select('feed_id','target').with_columns(pl.Series('score',p))
    metrics={k:float(official(scored.filter(mask[g]))['ndcg']) for k,mask in [('all',np.full(len(n),True)),('early',early),('late',late)]}
    x,inf,_=fit.matrix('test')
    xt=np.column_stack([fit.prepare_x(x,inf),extra('test',which)])
    p=model.predict(xt,num_iteration=step,num_threads=2).astype('f4')
    assert np.isfinite(p).all()
    np.save(OUT/f'{which}-test.npy',p)
    result=dict(source_feeds=SIZE,model=which,early_curve=report,step=step,metrics=metrics,organizer=sig)
    (OUT/f'{which}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('features',choices=('graph','priors','both','cold','disjoint'))
    name=args.parse_args().features
    train(name)
    predict(name)
