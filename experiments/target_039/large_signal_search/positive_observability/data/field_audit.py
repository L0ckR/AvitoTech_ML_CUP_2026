"""Inventory categorical sign and check that the full source snapshot encoding is injective."""
import numpy as np
import polars as pl
from ...sequential_transducer.stage import inventory
from .stage import HIST,WORK,HERE,write


def main():
    paths=inventory('train')
    r=np.load(WORK/'roster.npz');look=r['look'];starts=r['starts']
    hist=np.load(WORK/'history-tokens.npy',mmap_mode='r')
    total=np.zeros(4,'i8');missing=np.zeros(4,'i8');mins=np.full(4,2**31-1,'i8');maxs=np.full(4,-2**31,'i8')
    mismatch=0;used=0
    for p in range(512):
        counts=pl.read_parquet(paths[p],columns=HIST)
        vec=[counts[k].explode().drop_nulls().to_numpy() for k in HIST]
        for j,v in enumerate(vec):
            total[j]+=len(v);missing[j]+=(v<0).sum();mins[j]=min(mins[j],v.min());maxs[j]=max(maxs[j],v.max())
        n=counts[HIST[0]].list.len().to_numpy().astype('i4');bases=np.r_[0,np.cumsum(n)]
        select=np.flatnonzero(look[starts[p]:starts[p+1]]>=0)
        m=n[select];i=np.repeat(select,m);local=np.arange(m.sum())-np.repeat(np.r_[0,np.cumsum(m)[:-1]],m)
        raw=bases[i]+local;idx=look[starts[p]+i];published=hist[idx,local]
        mask=(np.uint64(0xffffffff),np.uint64(255),np.uint64(255),np.uint64(255))
        shifts=(0,32,40,48)
        desired=np.zeros(len(raw),'u8')
        for v,b,s in zip(vec,mask,shifts):desired|=(v[raw].astype('u8')&b)<<s
        mismatch+=(published!=desired).sum();used+=len(published)
    result=dict(source_fields={k:dict(observations=int(total[j]),negative=int(missing[j]),minimum=int(mins[j]),maximum=int(maxs[j]))
           for j,k in enumerate(HIST)},audited_packed=used,noncanonical_packed=int(mismatch))
    write(HERE/'field-audit.json',result);print(result,flush=True)
if __name__=='__main__':main()
