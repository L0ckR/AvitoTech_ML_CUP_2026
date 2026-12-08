"""Within each real slate, match listing pairs by category, f3 and semantic distance."""
import json
import numpy as np
import polars as pl
from .features import HERE,BOUNDS
from ...market.graph import RAW_VAL,embeddings
from ...recovered_query.model import lookup
from ....learner.fit import FIT_END,TUNE_END


def main():
    val=pl.read_parquet(str(RAW_VAL/'impressions/*.parquet'),columns=['feed_id','user_id','timestamp','category_id','item_id__embedding_idx',
        'history__item_id','history__item_id__embedding_idx','f1','f2','f3']).filter(pl.col('timestamp')>FIT_END).sort('feed_id')
    m=embeddings(RAW_VAL)
    strata=[];hist=[]
    for row in val.iter_rows(named=True):
        cat=np.asarray(row['category_id']);ix=np.asarray(row['history__item_id__embedding_idx'],int);ids=np.asarray(row['history__item_id'],int)
        _,keep=np.unique(ids,return_index=True)
        keep=np.sort(keep[(ids[keep]>0)&(ix[keep]>=0)])
        hist.append(ix[keep])
        strata.append((int(row['timestamp']>TUNE_END),np.bincount(cat).argmax(),int(np.log2(len(cat))),min(3,len(keep)//64)))
    rng=np.random.default_rng(189140)
    _,labels=np.unique(strata,axis=0,return_inverse=True)
    buyers=val['user_id'].to_numpy(); donors=np.full(len(val),-1)
    for g in np.unique(labels):
        ix=rng.permutation(np.flatnonzero(labels==g))
        for i,j in zip(ix,np.roll(ix,1)):
            if i!=j and buyers[i]>0 and buyers[j]>0 and buyers[i]!=buyers[j]:donors[i]=j
    circles={}
    for r,row in enumerate(val.iter_rows(named=True)):
        if donors[r]<0 or not len(hist[r]) or not len(hist[donors[r]]): continue
        ix=np.asarray(row['item_id__embedding_idx'],int);q=lookup(m,ix)
        f3=np.asarray(row['f3'],np.float32);cat=np.asarray(row['category_id'])
        real=lookup(m,hist[r]); fake=lookup(m,hist[donors[r]])
        nearest=[(q@h.T).argmax(axis=1) for h in (real,fake)]
        wave='late' if row['timestamp']>TUNE_END else 'early'
        for field,other in [('f1','f2'),('f2','f1')]:
            v=np.asarray(row[field],np.float32); otherfield=np.asarray(row[other],np.float32)
            lo,hi=BOUNDS[field]
            _,groups,size=np.unique(v,return_inverse=True,return_counts=True)
            permitted=(v>lo)&(v<hi)&(ix>=0)
            cand=rng.permutation(np.flatnonzero(permitted&(size[groups]>1)))
            picks=[]
            used=set()
            for a in cand:
                if len(picks)>=4:break
                if groups[a] in used:continue
                siblings=np.flatnonzero((v==v[a]) & (ix>=0) & (np.arange(len(v))!=a))
                for b in rng.permutation(siblings)[:4]:
                    # Match exact category and f3, status of the other numerical field, geometry.
                    rivals=np.flatnonzero((cat==cat[b])&(f3==f3[b])&(v!=v[a])&permitted&
                                    ((otherfield==otherfield[a])==(otherfield[b]==otherfield[a]))&(abs(v-v[a])<.15))
                    if not len(rivals):continue
                    s=q@q[a]
                    k=rivals[np.argmin(np.abs(s[rivals]-s[b]))]
                    if abs(s[k]-s[b])>.035:continue
                    measure=[float(s[b]-s[k])]
                    for near in nearest:
                        measure+=list(map(float,[near[a]==near[b],near[a]==near[k]]))
                    picks.append(measure);used.add(groups[a]);break
            if picks:circles.setdefault((wave,field),[]).append((len(picks),np.mean(picks,axis=0)))
    result={}
    for (wave,field),records in circles.items():
        ns=[p[0] for p in records];m=np.stack([p[1] for p in records]);v=m.mean(0);d=m[:,1]-m[:,2]-m[:,3]+m[:,4]
        result.setdefault(wave,{})[field]=dict(eligible_feeds=len(ns),matched_triples=sum(ns),mean_cosine_difference=float(v[0]),
          own_shared_nearest_equal=float(v[1]),own_shared_nearest_rival=float(v[2]),donor_shared_nearest_equal=float(v[3]),
          donor_shared_nearest_rival=float(v[4]),difference_of_differences=float(d.mean()),
          descriptive_per_feed_se=float(d.std(ddof=1)/np.sqrt(len(d))))
    print(result)
    (HERE/'specificity.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
