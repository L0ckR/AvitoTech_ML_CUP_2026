"""Fit distances and conditional f2 transfer between distinct entities on independent old buyers."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import polars as pl
from scipy.sparse import coo_matrix
from ...market.graph import RAW_VAL,ROSTER
from ..build import WORK as ENTITIES

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-entity-geometry')
LIMIT=1536
LO,HI=np.float32(1/64),np.float32(63/64)


def dictionary(path):
    with np.load(path) as f:
        ids=f['ids']; group=f['group']; cf=f['confidence']
    allowed=(group>0)&(cf>=.85)
    unique,cnt=np.unique(group[allowed],return_counts=True)
    order=np.lexsort((unique,-cnt))[:LIMIT]
    accepted=unique[order]
    mapping=np.zeros(max(group.max(),0)+1,dtype=np.int32)
    mapping[accepted]=np.arange(1,len(accepted)+1)
    dense=np.zeros(ids.max()+1,np.int32)
    dense[ids[allowed]]=mapping[group[allowed]]
    return dense


def groups(z,table):
    ok=(z>=0)&(z<len(table))
    return np.where(ok,table[z.clip(0,len(table)-1)],0)


def main(smoke=False):
    path=ENTITIES/('ids.npz' if smoke else 'refined.npz')
    WORK.mkdir(exist_ok=True)
    table=dictionary(path);ng=int(table.max())+1
    files=list(json.loads(ROSTER.read_text()).values())
    if smoke:files=files[:4]
    known=pl.read_parquet(str(RAW_VAL/'impressions/*.parquet'),columns=['user_id','timestamp'])
    val_users=known.filter(pl.col('user_id')>0)['user_id'].unique()
    first=(pl.scan_parquet(files).filter((pl.col('user_id')>0)&~pl.col('user_id').is_in(val_users.implode()))
           .select('user_id','timestamp','feed_id').sort('timestamp','feed_id').unique('user_id',keep='first').collect())
    assert first['timestamp'].max()<known['timestamp'].min()
    keep=first['feed_id']
    allr=[];allg=[];allv=[];hist=np.zeros((ng,128),np.float64);n=0
    for path_raw in files:
        raw=pl.read_parquet(path_raw,columns=['feed_id','item_id','category_id','f2']).filter(pl.col('feed_id').is_in(keep.implode()))
        it=raw['item_id'];nr=it.list.len().to_numpy()
        r=np.repeat(np.arange(len(raw),dtype=np.int32),nr)
        gi=groups(it.explode().to_numpy(),table); f2=raw['f2'].explode().to_numpy()
        cat=raw['category_id'].explode().to_numpy()
        use=(gi>0)&np.isfinite(f2)&(f2>LO)&(f2<HI)
        r,g,v,c=r[use],gi[use],f2[use],cat[use]
        if len(r):
            key=r.astype(np.int64)*ng+g
            uniq,inv,count=np.unique(key,return_inverse=True,return_counts=True)
            rid=uniq//ng;gr=uniq%ng
            av=np.bincount(inv,weights=v)/count
            allr.append((rid+n).astype('i4'));allg.append(gr.astype('i4'));allv.append(av.astype('f4'))
            # One vote per buyer in the category dictionary, distributed over all covered candidates.
            w=1/np.bincount(r,minlength=len(raw))[r]
            hist+=np.bincount(g*128+c,weights=w,minlength=ng*128).reshape(ng,128)
        n+=len(raw)
    r=np.concatenate(allr);g=np.concatenate(allg);v=np.concatenate(allv)
    I=coo_matrix((np.ones(len(r),'f4'),(r,g)),shape=(n,ng)).tocsr()
    V=coo_matrix((v,(r,g)),shape=(n,ng)).tocsr()
    # The sum of pair weights is one for every buyer with at least two observed entities.
    number=np.diff(I.indptr).astype(float)
    w=np.divide(1.,np.maximum(1,number*(number-1)))
    sumgrp=np.asarray(I.sum(0))[0];mu=np.asarray(V.sum(0))[0]/sumgrp.clip(1)
    vf=V.astype('f8');vi=I.astype('f8')
    def mul(x,y,ww):return (x.T@y.multiply(ww[:,None]).tocsr()).toarray()
    sw=mul(vi,vi,w);sq=mul(vi,vi,w*w);s=mul(vf,vi,w);s2=mul(vf.power(2),vi,w);xy=mul(vf,vf,w)
    eff=sw**2/sq.clip(1e-12)
    den=sw.clip(1e-12);avg=s/den
    var=(s2/den-avg**2).clip(0);cov=xy/den-avg*avg.T
    shrink=eff/(eff+24)
    corr=cov/np.sqrt((var+.001)*(var.T+.001));corr=np.clip(corr,-1,1)
    beta=np.clip(cov/(var.T+.003),-2,2)*shrink
    intercept=(1-shrink)*mu[:,None]+shrink*avg-beta*avg.T
    # High when measurements agree across the same buyers; reliable pair estimates receive greater weight.
    d2=(s2+s2.T-2*xy)/den
    sim=shrink*np.exp(-np.maximum(0,d2)/.025)
    # Exposure-only cosine baseline uses the same buyers, with no f2 amplitude.
    exposure=sw/(np.sqrt(np.diag(sw)[:,None]*np.diag(sw)[None,:]).clip(1e-10))
    cg=hist/(np.linalg.norm(hist,axis=1,keepdims=True).clip(1e-6));category=cg@cg.T
    # Diagonal and unknown group can never supply a transfer.
    matrices=dict(sim=sim,corr=shrink*corr,exposure=exposure,category=category,beta=beta,intercept=intercept,eff=eff)
    for a in matrices.values():
        np.fill_diagonal(a,0);a[0]=0;a[:,0]=0
    tag='smoke' if smoke else 'production'
    np.savez(WORK/f'{tag}.npz',**{k:z.astype('f4') for k,z in matrices.items()},
             mu=mu.astype('f4'), count=sumgrp.astype('f4'))
    report=dict(dictionary=str(path),hash=hashlib.sha256(path.read_bytes()).hexdigest(),known_groups=ng-1,shards=len(files),buyers=n,
                buyer_group_measurements=len(r),buyers_with_comparisons=int((number>=2).sum()),unordered_edges_effective_n_ge_20=int(np.triu(eff>=20,1).sum()),
                training_latest_time=int(first['timestamp'].max()),first_val=int(known['timestamp'].min()))
    (HERE/f'{tag}.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true'); main(ap.parse_args().smoke)
