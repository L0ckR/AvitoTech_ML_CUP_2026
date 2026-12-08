"""Distill a privileged clicked anchor into a label-blind score on complete randomized feeds."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from ..data import ARCHIVE, WORK
from .....input_information.sequence_negatives.choice_pilot.data import WORK as FEATURES
from .....target_guided_updates.evaluate import assess,compare,official_scorer
from ....recovered_zeros.native_credit.fit import VAL_REPS

HERE=Path(__file__).resolve().parent
NAMES=['real','fake_anchor','sham','contrast']
GRID=[0,1/16,1/8,1/4,1/2]


def main():
    d=dict(np.load(ARCHIVE))
    f,i,y,b,off=(d[k] for k in ('f','i','y','b','off'))
    n=np.diff(off);heads=off[:-1]
    teacher=dict(np.load(WORK/'val.npz'))
    available=dict(np.load(WORK/'all-val.npz'))
    Y=np.stack([teacher['observed_'+k] for k in ('real','real_fake','sham')],axis=-1)
    Y=np.column_stack((Y,Y[:,0]-Y[:,1]))
    raw=np.stack([available['unknown_'+k] for k in ('real','real_fake','sham')],axis=-1)
    valid=teacher['valid']; seed=teacher['seed']
    assert np.all(y[seed[valid]]==1)
    key=pl.read_parquet(VAL_REPS/'seed42-keys.parquet')
    ix=np.lexsort((key['item_id'].to_numpy(),key['feed_id'].to_numpy()))
    np.testing.assert_array_equal(key['feed_id'].to_numpy()[ix],f)
    np.testing.assert_array_equal(key['item_id'].to_numpy()[ix],i)
    np.testing.assert_array_equal(key['target'].to_numpy()[ix],y)
    ref=pl.read_parquet(FEATURES/'val-keys.parquet')
    np.testing.assert_array_equal(ref['feed_id'],f)
    np.testing.assert_array_equal(ref['item_id'],i)
    h=np.load(VAL_REPS/'seed42-hidden.npy',mmap_mode='r')
    extra=np.load(FEATURES/'val-X.npy',mmap_mode='r')
    def inputs(j):
        sl=slice(off[j],off[j+1]);z=h[ix[sl]]
        base=b[sl]
        p=np.exp(base.astype('f8')-base.max());p/=p.sum()
        center=p@z
        relation=z*(center-z.mean(0))
        return np.column_stack((z,relation,extra[sl],base,raw[sl])).astype('f4')
    def keep(j):
        return np.arange(off[j],off[j+1])!=seed[j]
    def centered_pair(a):
        return a-a.mean(axis=0)
    xs=[];ys=[];mass=[]
    for j in np.flatnonzero(valid&d['fit']):
        k=keep(j)
        v=inputs(j)[k]
        xs.append(centered_pair(v));ys.append(centered_pair(Y[off[j]:off[j+1]][k]))
        mass.append(np.full(len(v),1/len(v)))
    fit_feeds=len(xs)
    x=np.concatenate(xs).astype('f8')
    obs=np.concatenate(ys).astype('f8')
    w=np.concatenate(mass)/fit_feeds
    scales=np.maximum(np.sqrt(w@(x*x)),.025)
    x/=scales
    gram=x.T@(w[:,None]*x)
    gram.flat[::len(scales)+1]+=.1
    coeff=np.linalg.solve(gram,x.T@(w[:,None]*obs))/scales[:,None]
    del x,gram,xs
    pred=np.empty((len(f),len(NAMES)),'f8')
    for j,(a,c) in enumerate(zip(heads,off[1:])):
        pred[a:c]=centered_pair(inputs(j).astype('f8')@coeff)
    def explain(part):
        loss=np.zeros(4);variance=np.zeros(4);dot=np.zeros(4);power=np.zeros(4)
        for j in np.flatnonzero(valid&d[part]):
            sl=slice(off[j],off[j+1]);m=keep(j)
            expected=centered_pair(Y[sl][m].astype('f8'));actual=centered_pair(pred[sl][m])
            loss+=((expected-actual)**2).mean(0);variance+=(expected**2).mean(0)
            power+=(actual**2).mean(0);dot+=(actual*expected).mean(0)
        return dict(feeds=int((valid&d[part]).sum()),r2=dict(zip(NAMES,1-loss/variance)),
                    correlation=dict(zip(NAMES,dot/np.sqrt(variance*power))))
    result=dict(fit_labeled_feeds=fit_feeds,fit_labeled_rows=len(obs),target_fit_all=int(d['fit'].sum()),
                report={k:explain(k) for k in ('fit','cal','early','late')},selected={},waves={})
    fit=np.repeat(d['fit'],n);wb=np.repeat(1/n,n)[fit];wb/=wb.sum()
    b0=b.astype('f8')-np.repeat(np.add.reduceat(b.astype('f8'),heads)/n,n)
    v0=wb@(b0[fit]**2)
    slope=(wb*b0[fit])@pred[fit]/v0
    pred-=b0[:,None]*slope
    factor=np.sqrt(v0/(w@(obs[:,0]**2)))
    pred*=factor
    cal=np.repeat(d['cal'],n)
    bcal=assess(b[cal],f[cal],i[cal],y[cal])
    dose=[]
    for k,name in enumerate(NAMES):
        curve=[float((assess((b[cal].astype('f8')+a*pred[cal,k]).astype('f4'),f[cal],i[cal],y[cal])['ndcg']-bcal['ndcg']).mean()) for a in GRID]
        dose.append(GRID[np.argmax(curve)])
        result['selected'][name]=dict(weight=dose[-1],curve=curve)
    judge=official_scorer()
    for part in ('early','late'):
        m=np.repeat(d[part],n);ff,ii,yy=f[m],i[m],y[m]
        base=assess(b[m],ff,ii,yy,judge);entry={};same=[]
        for k,arm in enumerate(NAMES):
            def evaluate(a):
                return assess((b[m].astype('f8')+a*pred[m,k]).astype('f4'),ff,ii,yy,judge)
            same.append(evaluate(dose[0]))
            entry[arm]=dict(selected=compare(evaluate(dose[k]),base,yy),equal=compare(same[-1],base,yy),
                            fixed=compare(evaluate(.125),base,yy))
        entry['true_vs_control']={arm:compare(same[0],same[k],yy) for k,arm in enumerate(NAMES) if k in (1,2)}
        result['waves'][part]=entry
    np.savez(WORK/'target-distill-model.npz',coeff=coeff,slope=slope,factor=factor,dose=np.asarray(dose))
    (HERE/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print({k:v['real']['selected']['delta'] for k,v in result['waves'].items()})

if __name__=='__main__':
    main()
