"""Additional hidden-pair diagnostic within the same original semantic topic and exact catalog degree."""
import json
import numpy as np
import polars as pl
from .data import HERE,WORK,EXACT,SHARED,ORIGINAL
from .holdout import mapping
from .evaluate import normalized
def main():
    z=np.load(WORK/'graph.npz');ids=z['ids']
    a=pl.read_parquet(SHARED/'query.parquet',columns=['item_id','node'])
    b=pl.read_parquet(ORIGINAL/'query-history.parquet',columns=['item_id','node'])
    u=(pl.concat([a.cast(b.schema),b]).filter(pl.col('node')>=0).group_by('item_id','node').len().sort('item_id','len','node',descending=[False,True,False])
       .unique('item_id',keep='first',maintain_order=True))
    node=np.full(len(ids),-1,'i4');ix=mapping(u['item_id'].to_numpy(),ids);ok=ix>=0;node[ix[ok]]=u['node'].to_numpy()[ok]
    x=np.load(WORK/'hidden.npz');an,p,n=[x[k] for k in ['anchor','positive','negative']]
    common=(node[p]>=0)&(node[p]==node[n]);without=~x['hit_positive']&~x['hit_negative']
    vv=np.load(WORK/'vectors.npy',mmap_mode='r');perm=np.load(WORK/'map.npz')['sham'];prior=np.linalg.inv(np.load(WORK/'gram.npy').astype(float)+10*np.eye(vv.shape[1]))
    def als(a,p,b):return np.einsum('ij,ij->i',vv[a]@prior,vv[p]-vv[b])
    sv=np.load(ORIGINAL/'item-factors.npy',mmap_mode='r');su=mapping(ids,np.load(EXACT/'terms.npy',mmap_mode='r'))
    sc={'als':als(an,p,n),'sham':als(perm[an],perm[p],perm[n]),
        'svd':np.einsum('ij,ij->i',normalized(sv[su[an]]),normalized(sv[su[p]])-normalized(sv[su[n]]))}
    out={}
    for k,m in [('same_topic_targets',common),('same_topic_targets_without_either_direct',common&without),('anchor_and_both_same_topic_without_either_direct',common&without&(node[an]==node[p]))]:
        out[k]={'pairs':int(m.sum()),'accuracy':{s:float(np.mean((v[m]>0)+.5*(v[m]==0))) for s,v in sc.items()}}
    (HERE/'topic-check.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
