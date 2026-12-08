"""Decompose already frozen coefficients exactly into demand and slate geometry."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from concurrent.futures import ThreadPoolExecutor
from .stage import WORK,ARCHIVE,VAL,COMMON,CONDITIONAL,embeddings,RAW_VAL,unit,save
from .evaluate import pair_stats


def main():
    with np.load(VAL) as v: data={k:v[k] for k in ('cand_idx','offset','feed','item')}
    with np.load(ARCHIVE) as z:d={k:z[k] for k in ('f','i','y','b','off','fit','cal','early','late')}
    d['f']=np.asarray(d['f']);t=embeddings(RAW_VAL)
    x=np.load(WORK/'val.npy',mmap_mode='r')
    history=x[:,COMMON.index('history_valid')]>0
    alpha=x[:,len(COMMON)+CONDITIONAL.index('coef_half32')]
    ff=np.repeat(data['feed'],np.diff(data['offset']));idx=np.lexsort((data['item'],ff));back=np.empty(len(ff),'i4');back[idx]=np.arange(len(ff))
    supply=np.zeros(len(ff),'f4')
    def one(j):
        a,b=data['offset'][j:j+2]; ix=data['cand_idx'][a:b];c=unit(t[ix.clip(0)]);ok=np.flatnonzero((ix>=0)&c.any(1));c=c[ok];m=len(c)
        if not m:return back[a:b][ok],np.zeros(0)
        K=np.exp((np.clip(c@c.T,-1,1).astype('f8')-1)*5);K.flat[::m+1]=1.2
        u=cho_solve(cho_factor(K,check_finite=False,overwrite_a=True),np.ones(m),check_finite=False)
        return back[a:b][ok],u/u.sum()-1/m
    with ThreadPoolExecutor(max_workers=3) as pool:
        for rows,z in pool.map(one,range(len(data['feed']))):
            supply[rows]=z
    supply[~history]=0
    scores={'full_coefficient':alpha,'geometry_only':supply,'history_only':alpha-supply}
    np.save(WORK/'geometry-only.npy',supply)
    pair=np.load(WORK/'pairs.npy');a,b=pair.T;dd={}
    for tag in ('cal','early','late'):
        t0=d[tag];use=t0[np.searchsorted(d['off'][1:],a,side='right')]&(d['y'][a]!=d['y'][b])
        h=a[use];q=b[use];delta=scores['history_only'][h]-scores['history_only'][q];geo=supply[h]-supply[q];yy=d['y'][h].astype(float)-d['y'][q]
        disagree=(delta*geo)<0
        dd[tag]={k:pair_stats(v,pair,d,t0,d['b']) for k,v in scores.items()}
        dd[tag]['disagree']=dict(pairs=int(disagree.sum()),history_correct=int((yy[disagree]*delta[disagree]>0).sum()),geometry_correct=int((yy[disagree]*geo[disagree]>0).sum()))
    save('decomposition',dd)


if __name__=='__main__':main()
