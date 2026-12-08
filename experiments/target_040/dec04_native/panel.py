"""Cross-fit a logged-order detector on the bounded train roster using no click labels."""
import argparse
import hashlib
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit
from scipy.stats import norm

from ..fdx_pilot.train import training_indices

FLAT=Path(".cache/target040/reference-inputs/flat")
OUT=Path("/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec04_native")
CELL=np.array([12,20,30,50,80,120,190,250])
SEED=61192


def ranges(roster):
    boundaries=np.r_[0,np.flatnonzero(np.diff(roster)!=1)+1,len(roster)]
    for lo,hi in zip(boundaries[:-1],boundaries[1:]):
        for a in range(lo,hi,1024):
            yield slice(a,min(a+1024,hi))


def standardize(raw, start, n, group):
    a=np.nan_to_num(raw.astype("f4"),nan=0.,posinf=0.,neginf=0.)
    mean=(np.add.reduceat(a.astype("f8"),start,axis=0)/n[:,None]).astype("f4")
    a-=mean[group]
    std=np.sqrt(np.add.reduceat((a*a).astype("f8"),start,axis=0)/n[:,None]).astype("f4")
    a/=np.maximum(std[group],1e-5)
    return a.clip(-4,4)


def posterior(z, sizes, gaps=None):
    cell=np.digitize(sizes,CELL)
    prob=np.empty_like(z)
    stats=[]
    for k in np.unique(cell):
        mask=(cell==k)
        x=z[mask].clip(-20,30)
        pi,mu,sigma=.25,max(1.0,float(np.quantile(x,.78))),2.
        if gaps is not None:
            g=np.digitize(gaps[mask], [0.,.015,.035,.065,.10,.15,.25,.4],right=True)
            ratio=np.zeros(9)
        for _ in range(60):
            odds=np.log(pi/(1-pi))+norm.logpdf(x)-norm.logpdf(x,mu,sigma)
            if gaps is not None: odds+=ratio[g]
            w=expit(odds)
            if gaps is not None:
                gr=np.bincount(g,weights=w,minlength=9)+5
                go=np.bincount(g,weights=1-w,minlength=9)+5
                ratio=np.log(gr/gr.sum())-np.log(go/go.sum())
            pi=float(np.clip(w.mean(),.025,.85))
            mu=max(.8,float(np.average(x,weights=1-w)))
            sigma=float(np.clip(np.average((x-mu)**2,weights=1-w)**.5,.85,8.))
        prob[mask]=w
        stats.append(dict(cell=int(k),share=pi,mu=mu,sigma=sigma))
    return prob,stats


@lru_cache(maxsize=1)
def block_features(block):
    path=FLAT.parent/"blocks/train"/f"{block:04d}.npz"
    with np.load(path) as archive:
        return archive["features"]


def local_context(start, stop, first_feed, last_feed, offsets):
    columns=[*range(5,10),15,16,17,18,19,20,22,24,25,26,27,28,29,30,31,32,34,35,36,37,52,53,54,55]
    parts=[]
    for block in range(first_feed//2048,last_feed//2048+1):
        left=offsets[block*2048]
        block_data=block_features(block)
        a,b=max(start-left,0),min(stop-left,len(block_data))
        parts.append(block_data[a:b,columns].astype("f4"))
    x=np.concatenate(parts) if len(parts)>1 else parts[0]
    # Multiple retrieval channels can explain the same position in the production order.
    return np.column_stack([x,x[:,5]*x[:,6],x[:,0]*x[:,6],x[:,0]*x[:,5],
                            x[:,6]*x[:,-1],np.maximum(x[:,5],x[:,6])])


def main(context, use_gaps):
    OUT.mkdir(exist_ok=True,parents=True)
    table=pl.read_parquet(FLAT/'train/feeds.parquet')
    ids=training_indices(len(table),630242,20261202)[:630241]
    n=table['M'].to_numpy()[ids].astype("i8")
    off=table['cand_off'].to_numpy()
    users=table['user_id'].to_numpy()[ids]
    feed=table['feed_id'].to_numpy()[ids]
    eligible_users=np.unique(np.concatenate([pl.read_parquet(FLAT/s/'feeds.parquet',columns=['user_id'])['user_id'].to_numpy() for s in ('val','test')]))
    ok=~np.isin(users,eligible_users[eligible_users>0])
    folds=np.remainder(np.where(users>0,users,-1-feed).astype("i8")*2654435761,2)
    flat=lambda k:np.load(FLAT/'train'/('cand_'+k+'.npy'),mmap_mode='r')
    nums=[flat(f'f{i}') for i in range(1,6)]
    pos=flat("pos")
    dim=39 if context else 5
    mat=np.zeros((2,dim,dim))
    rhs=np.zeros((2,dim))
    z=np.zeros(len(ids),'f4')
    gap=np.zeros_like(z)
    for pass_no in (0,1):
        for sl in ranges(ids):
            ii=ids[sl]
            size=n[sl]
            cr=slice(off[ii[0]],off[ii[-1]]+size[-1])
            starts=np.cumsum(size)-size
            group=np.repeat(np.arange(len(ii)),size)
            values=np.column_stack([v[cr] for v in nums])
            if context:
                values=np.column_stack([values,local_context(cr.start,cr.stop,ii[0],ii[-1],off)])
            if values.shape[1]!=dim: raise ValueError(f"Unexpected number of proxy features {values.shape}")
            x=standardize(values,starts,size,group)
            yr=-standardize(pos[cr,None],starts,size,group)[:,0]
            if pass_no==0:
                shown=np.maximum.reduceat(pos[cr],starts).astype("i4")+1
                gap[sl]=1-size/shown
            for k in range(2):
                use=(folds[sl]==k)
                if pass_no==0:
                    m=(use&ok[sl])[group]
                    mat[k]+=x[m].T@x[m]
                    rhs[k]+=x[m].T@yr[m]
                elif use.any():
                    s=x@coef[1-k]
                    dot=np.add.reduceat(s*yr,starts)
                    sq=np.add.reduceat(s*s,starts)*np.add.reduceat(yr*yr,starts)
                    zz=dot/np.sqrt(sq.clip(1e-8))*np.sqrt(size-1)
                    z[sl][use]=zz[use]
        if pass_no==0: coef=np.stack([np.linalg.solve(m+100*np.eye(dim),b) for m,b in zip(mat,rhs)])
    p,stats=posterior(z,n,gap if use_gaps else None)
    rng=np.random.default_rng(SEED)
    eligible=np.flatnonzero(ok)
    uniform=np.sort(rng.choice(eligible,160000,replace=False))
    adapt=[]
    cell=np.digitize(n,CELL)
    for k in np.unique(cell[uniform]):
        pool=eligible[cell[eligible]==k]; weights=.075+p[pool].astype("f8")**2
        adapt.extend(rng.choice(pool,(cell[uniform]==k).sum(),replace=False,p=weights/weights.sum()))
    adapt=np.sort(adapt)
    # Controls already present in both appear once in the union.
    shared=np.union1d(uniform,adapt)
    fp=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()
    stem=("panel-context" if context else "panel")+("-gaps" if use_gaps else "")
    np.savez(OUT/(stem+".npz"),roster=ids,uniform=uniform,adapted=adapt,joint=shared,prob=p)
    info=dict(roster_sha256=fp,roster=len(ids),calibration_feeds=int(ok.sum()),comparison_feeds=len(uniform),
              selected_unique=len(shared),position_proxy_coef=coef.tolist(),mixture=stats,
              avg_p_uniform=float(p[uniform].mean()),avg_p_adapted=float(p[adapt].mean()))
    (OUT/(stem+".json")).write_text(json.dumps(info,indent=2)+"\n")
    print(info,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--context",action="store_true")
    parser.add_argument("--gaps",action="store_true")
    args=parser.parse_args()
    main(args.context,args.gaps)
