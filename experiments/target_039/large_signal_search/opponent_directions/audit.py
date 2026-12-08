"""Independent physical source rows and test the symmetric matcher criteria at raw precision."""
import json
from pathlib import Path

import numpy as np
import polars as pl
from .source import SOURCE,WORK,HERE,RAW_TRAIN,embeddings
from ..supervised_item_identity.trajectory_choice.data import catalog
from ..shared_assortment.stage import FILES


def main():
    x=np.load(WORK/'triples.npy',mmap_mode='r')
    rng=np.random.default_rng(1153458)
    src={int(Path(p).name.split('-')[1]):p for p in FILES}
    ro=pl.read_parquet(SOURCE/'roster.parquet').sort('doc')
    _,part,local=catalog('train')
    f=ro['feed_id'].to_numpy()[x[:,0]]
    shards=rng.choice(512,12,replace=False)
    bank=embeddings(RAW_TRAIN)
    checks=0
    mincos=1.;maxgap=0.
    for sh in shards:
        idx=rng.choice(np.where(part[f]==sh)[0],8,replace=False)
        want=f[idx]
        raw=pl.read_parquet(src[sh],columns=['feed_id','user_id','item_id','item_id__embedding_idx','target','pos','category_id'])[local[want]]
        for index,feed in zip(idx,raw.iter_rows(named=True),strict=True):
            doc,j,w,m,jx,wx,mx,c,jp,wp,mp=x[index]
            assert feed['feed_id']==f[index] and feed['user_id']==ro.item(doc,'user_id')
            pos=np.asarray(feed['pos']); y=np.asarray(feed['target'])
            assert pos[y>0].max()>max(jp,wp,mp) and max(jp,wp,mp)<64
            for item,embed,p,t in [(j,jx,jp,0),(w,wx,wp,1),(m,mx,mp,0)]:
                where=np.where((pos==p)&(np.asarray(feed['item_id'])==item))[0]
                assert len(where)==1
                k=where[0]
                assert y[k]==t and feed['category_id'][k]==c and feed['item_id__embedding_idx'][k]==embed
            u=bank[[jx,wx,mx]].astype('f8');u/=np.linalg.norm(u,axis=1,keepdims=True)
            v=u[1:]@u[0]
            mincos=min(mincos,v.min());maxgap=max(maxgap,abs(v[0]-v[1]))
            assert min(v)>=.55-1e-6 and abs(np.diff(v)[0])<=.10+1e-6
            assert (wp-jp)*(mp-jp)>0 and max(abs(wp-jp),abs(mp-jp))<=8 and abs(wp-mp)<=3
            checks+=1
    report=dict(raw_triples=checks,physical_shards=len(shards),lowest_observed_cosine=float(mincos),largest_similarity_difference=float(maxgap))
    (HERE/'raw-audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)

if __name__=='__main__': main()
