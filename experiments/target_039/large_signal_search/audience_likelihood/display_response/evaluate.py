"""Held real choices and official full-slate NDCG with frozen calibration."""
import json
from pathlib import Path

import numpy as np
import polars as pl
from ...supervised_item_identity.evaluate import fit_weight
from ...supervised_item_identity.trajectory_choice.evaluate import extended
from ...target_guided_updates.consensus.evaluate import inputs
from ...target_guided_updates.evaluate import FIT_END,TUNE_END,assess,components,merge,official_scorer
from .stage import HERE, WORK, TAGS, TRAJ, QUERY, onefile


def dump(name,data):
    (HERE/(name+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def accuracy(v):
    return float(np.mean((v>0)+.5*(v==0))) if len(v) else None


def source():
    result={}
    for tag in TAGS:
        bank=np.load(WORK/f'{tag}.npz')
        resh=lambda k:bank[k].reshape(-1,2,2)
        raw,sham=resh('real'),resh('sham')
        with np.load(Path('/tmp/avito-crossed-slate-r02')/f'source-{tag}.npz') as z:
            rr=onefile(TRAJ/tag,'roster')
            np.testing.assert_array_equal(rr,z['roster'])
            frozen=z['base'].reshape(-1,2,2)
        result[tag]={}
        for name,ok in [('any_evidence',(resh('count')>0).any((1,2))),
                        ('both_items_supported',(resh('count')>0).all((1,2))),
                        ('both_items_supported_with_sham',resh('common').all((1,2)))]:
            scores={'real':raw,'sham':sham,'native':frozen,'native_plus_real':frozen+raw,'native_plus_sham':frozen+sham}
            out={}
            for k,v in scores.items():
                m=v[ok,:,0]-v[ok,:,1]
                joint=m.sum(1)
                out[k]=dict(correct_within_menu=accuracy(m.ravel()),correct_joint_assignment=accuracy(joint),
                            joint_correct=int((joint>0).sum()),ties=int((joint==0).sum()))
            result[tag][name]=dict(quadruples=int(ok.sum()),scores=out)
    dump('source',result)


def official():
    raw=np.load(WORK/'val.npz')
    d,_=inputs()
    f,i,t,y,b,cal=(d[k] for k in ('f','i','t','y','b','prior'))
    keys=pl.read_parquet(QUERY/'witness.parquet',columns=['feed_id','item_id'])
    np.testing.assert_array_equal(f,keys['feed_id']);np.testing.assert_array_equal(i,keys['item_id'])
    prior=pl.read_parquet('/tmp/avito-conditional-audience/recent-val.parquet').sort(['feed_id','item_id'])
    np.testing.assert_array_equal(f,prior['feed_id']);np.testing.assert_array_equal(i,prior['item_id'])
    previous=prior['seen'].to_numpy().astype(bool)
    valid=raw['count']>0;common=raw['common'];real=raw['real'];sham=raw['sham']
    assert np.all(real[~valid]==0) and np.all(sham[~common]==0) and np.all(~common|valid)
    rms=float(np.sqrt(np.mean(real[cal&valid].astype('f8')**2)))
    signals={'real':real,'real_common':np.where(common,real,0.),'sham':sham}
    models={'base':b}; fits={}
    for k,a in signals.items():
        models[k],fits[k]=fit_weight(b,a.astype('f8')/max(rms,1e-9),d)
        models[k+'_at_min_nonzero']=merge(b,a.astype('f8')/max(rms,1e-9),1/32)
    models['sham_fixed']=merge(b,sham.astype('f8')/max(rms,1e-9),fits['real_common']['weight'])
    # The repeated exact cases are anchored to earlier observations only. A category or candidate substitution
    # on this shared support receives the same bonus scale as the canonical item.
    out=dict(rms_supported_calibration=rms,weights=fits,waves={})
    judge=official_scorer()
    for w,mask in [('calibration',cal),('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=f[mask],i[mask],y[mask]; starts,_=components(ff)
        scores={k:assess(a[mask],ff,ii,yy,judge) for k,a in models.items()}
        coverage={}
        for name,avail in [('any_exact_cases',valid),('positive_cases_at_least_2',raw['count']>=2),
                           ('shared_with_sham',common),('no_previous_contrast',valid&~previous)]:
            z=avail[mask]
            oracle=np.where(z,np.where(yy>0,b[mask].max()+1,b[mask].min()-1),b[mask])
            ideal=assess(oracle,ff,ii,yy,judge)
            coverage[name]=dict(rows=int(z.sum()),positives=int(yy[z].sum()),
                                feeds=int(np.maximum.reduceat(z,starts).sum()),
                                oracle_delta=float(np.mean(ideal['ndcg']-scores['base']['ndcg'])))
        pairs=[(k,'base') for k in models if k!='base']+[('real_common','sham'),('real_common','sham_fixed'),
                                                        ('real_common_at_min_nonzero','sham_at_min_nonzero')]
        comparisons={a+'_vs_'+ref:extended(scores[a],scores[ref],yy,ff) for a,ref in pairs}
        out['waves'][w]=dict(feeds=len(starts),rows=len(ff),positives=int(yy.sum()),coverage=coverage,
                ndcg={k:v['summary']['ndcg'] for k,v in scores.items()},comparisons=comparisons)
    dump('results',out)


if __name__=='__main__':
    source();official()
