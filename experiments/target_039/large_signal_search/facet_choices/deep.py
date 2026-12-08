"""Within each deep positive's semantic neighborhood, compare a higher and a lower baseline rival."""
import json
import numpy as np
import polars as pl
from .fit import HERE,WORK,CHOICE,RAW_VAL,embeddings,unit
from .evaluate import baselines,components,FIT_END,TUNE_END,decomposition
from research.semantic_ids_20261118.quantize import encode


def main():
    raw,_,_,bases,_=baselines();ss=pl.read_parquet(WORK/'scores.parquet')
    with np.load(CHOICE/'val.npz') as d:
        cand=d['cand_idx'];cat=d['cat'];hist=d['hist_idx'][:,:16];hc=d['hcat'][:,:16]
    with np.load('research/semantic_ids_20261118/codebooks.npz') as b:book=(b['first'],b['second'])
    table=embeddings(RAW_VAL);f,i,y,t=[raw[k].to_numpy() for k in ['feed_id','item_id','target','timestamp']]
    st,ns=components(f);rank,_=decomposition(bases['choice_release'],f,y,i)
    sig={k:ss[k].to_numpy() for k in ['same_real','other_real','same_donor','other_donor']}
    output={}
    for name,w in [('early',(t[st]>FIT_END)&(t[st]<=TUNE_END)),('late',t[st]>TUNE_END)]:
        records=[]
        for a in np.flatnonzero(w):
            off=st[a];sl=slice(off,off+ns[a]);ix=cand[sl];good=ix>=0;r=rank[sl];yy=y[sl];cg=cat[sl]
            p=np.flatnonzero((yy>0)&(r>30)&good)
            if not len(p):continue
            geom=unit(table[ix.clip(0)].astype('f4'));sid=encode(table[ix.clip(0)],book)
            hg=unit(table[hist[a].clip(0)].astype('f4'));cs=geom@hg.T;havailable=hist[a]>=0
            scores={k:z[sl] for k,z in sig.items()}
            for lhs in p:
                pool=(yy==0)&good&(cg==cg[lhs])&(sid[:,0]==sid[lhs,0])&(np.abs(r-r[lhs])<=30)&(r>30)
                left=np.flatnonzero(pool&(r<r[lhs]));right=np.flatnonzero(pool&(r>r[lhs]))
                if not len(left) or not len(right):continue
                # Match rank gaps symmetrically, then take the closest raw-vector substitutes.
                lg=r[lhs]-r[left];rg=r[right]-r[lhs];difference=np.abs(lg[:,None]-rg[None,:])
                if difference.min()>2:continue
                cosine=geom@geom[lhs];cost=np.where(difference<=2,cosine[left,None]+cosine[right][None,:],-5.)
                l,k=np.unravel_index(cost.argmax(),cost.shape);neg=np.array([left[l],right[k]])
                for relation in ['same','other']:
                    cond=havailable&((hc[a]==cg[lhs])==(relation=='same'))
                    scores['cos_'+relation]=cs[:,cond].max(1) if cond.any() else np.zeros(len(ix))
                rate=lambda v:float(np.mean((v[lhs]>v[neg])+.5*(v[lhs]==v[neg])))
                records.append((a,dict(**{key:rate(v) for key,v in scores.items()},cosine=float(cosine[neg].mean()),gap=float(abs(lg[l]-rg[k])))))
        feeds=np.array([a for a,row in records]);order,count=np.unique(feeds,return_counts=True);weight=1/count[np.searchsorted(order,feeds)]
        output[name]={'feeds':len(order),'deep_positives_paired':len(feeds),'feed_weighted':{k:float(np.average([r[k] for _,r in records],weights=weight)) for k in records[0][1]}}
    (HERE/'deep-pairs.json').write_text(json.dumps(output,indent=2)+'\n');print(output,flush=True)

if __name__=='__main__':main()
