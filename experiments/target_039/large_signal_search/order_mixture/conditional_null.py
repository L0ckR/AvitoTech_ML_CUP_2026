"""Repeat the selector on truly shuffled orders before interpreting residual order evidence."""
import json
import numpy as np
import polars as pl
from .select import load,draw_order,paired,SEED,BINS,HERE,WORK


def sample(prob, use, mode, quota, bank, seed):
    rng=np.random.default_rng(seed)
    odds=np.minimum(12,(1-prob)/np.maximum(.005,prob)) if mode=='ratio' else np.ones(len(prob))
    return np.concatenate([draw_order(odds,np.flatnonzero(use&(bank==j)),int(nn),rng) for j,nn in enumerate(quota)])


def main():
    meta,_=load();p=np.load(WORK/'preds.npz')
    old=json.loads((HERE/'selection.json').read_text())
    f,n,t,u=[meta[k].to_numpy() for k in ('feed_id','size','timestamp','user_id')]
    rng=np.random.default_rng(SEED)
    tr=t<old['cut']
    rows=np.flatnonzero(~tr&~np.isin(u,u[tr&(u!=0)]))
    rng.shuffle(rows);key=np.where(u[rows]>0,u[rows].astype('i8'),-1-f[rows].astype('i8'))
    rows=np.sort(rows[np.unique(key,return_index=True)[1]])
    pool=np.zeros(len(f),bool);pool[rows]=True;newpool=(rng.random(len(f))<.38)&pool
    bands=np.searchsorted(BINS,n);quota=old['quota']
    chosen=sample(p['full_0'],newpool,'ratio',quota,bands,SEED+1)
    original=pl.read_parquet(HERE/'rosters.parquet').filter(pl.col('arm')=='new')
    assert np.array_equal(f[chosen],original['feed_id'].to_numpy())
    placebo=sample(p['full_1'],newpool,'ratio',quota,bands,SEED+1)
    halfa=sample(p['half_3'],newpool,'ratio',quota,bands,SEED+6)
    halfnull=sample(p['half_4'],newpool,'ratio',quota,bands,SEED+6)
    def win(key,l,r,ix): return paired(p[key+'_'+str(l)][ix],p[key+'_'+str(r)][ix])
    rowsout={}
    for I in [-1,0,1,2,3]:
        cut=lambda ix: ix if I==-1 else ix[bands[ix]==I]
        raw,synthetic,half,hplace=map(cut,(chosen,placebo,halfa,halfnull))
        rowsout[str(I)]=dict(n=len(raw), observed=win('validation_only',0,2,raw),
            chosen_shuffled_vs_second_shuffled=win('validation_only',1,2,synthetic),
            actual_other_half=win('half_validation',5,6,half),
            actual_other_half_after_null_selection=win('half_validation',5,6,hplace))
    # Fixed events: lowest quantiles of learned order scores under an independent uniform shuffle.
    # Among a mixture with fraction alpha exactly uniform, P_obs(E) >= alpha * P_uniform(E).
    # These are empirical ratios, including sampling uncertainty and conditioning on collector filters.
    split=int(np.median(t[rows]))
    bounds={}
    for j in range(4):
        bset=rows[bands[rows]==j]
        ref=bset[t[bset]<=split]
        thresholds=np.quantile(p['full_1'][ref],[.02,.05,.1,.25])
        out=[]
        for name,ix in [('first_dates',ref),('later_dates',bset[t[bset]>split])]:
            z=[]
            for threshold in thresholds:
                obs=int((p['full_0'][ix]<=threshold).sum()); null=int((p['full_2'][ix]<=threshold).sum())
                z.append({'observed':obs,'null':null,'empirical_ratio':obs/max(null,1)})
            out.append(dict(period=name,feeds=len(ix),bands=z))
        bounds[str(j)]=out
    report=dict(conditional=rowsout,mixture= bounds)
    (HERE/'conditional-null.json').write_text(json.dumps(report,indent=2)+'\n')
    print(rowsout['-1'],[(j,round(min(t['empirical_ratio'] for t in v[1]['bands']),3)) for j,v in bounds.items()])


if __name__=='__main__':main()
