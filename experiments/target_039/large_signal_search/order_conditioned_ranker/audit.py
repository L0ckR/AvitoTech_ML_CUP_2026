"""Perturb the candidate's entire side and verify the opposite-side policy estimate byte for byte."""
import ctypes
import json
import numpy as np
import polars as pl
from .stage import WORK,HERE,FEAT,components

def main():
    p=sorted((FEAT/'train').glob('*.parquet'))[0];root=WORK/f'{int(p.name.split("-")[1]):03}'
    h=pl.read_parquet(root.with_suffix('.meta.parquet')).head(256)
    d=(pl.scan_parquet(p).filter(pl.col('feed_id').is_in(h['feed_id'].implode())).select(
        'feed_id','pos','item_id','f1','f2','f3','f4','f5','embedding_cosine','category_id').sort('feed_id','pos').collect())
    f=d['feed_id'].to_numpy();st,n=components(f);nf=len(n);off=np.r_[st,len(f)].astype('i8');fid=np.ascontiguousarray(f[st],dtype='i4')
    item=np.ascontiguousarray(d['item_id'],dtype='i4');cat=np.ascontiguousarray(d['category_id'],dtype='i4')
    raw=np.ascontiguousarray(d.select('f1','f2','f3','f4','f5','embedding_cosine').to_numpy(),dtype='f4')
    lib=ctypes.CDLL(str(WORK/'half.so'));fn=lib.clean_stats;fn.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*7
    def query(ix,rr,cc):
        out=np.zeros((nf,2,2,32),'f4');side=np.empty(len(f),'u1')
        args=[off,fid,np.ascontiguousarray(item[ix]),np.ascontiguousarray(rr[ix]),np.ascontiguousarray(cc[ix]),out,side]
        fn(nf,*[v.ctypes.data for v in args]);return out,side
    ds,side=query(np.arange(len(f)),raw,cat)
    stored=np.load(root.with_suffix('.order.npy'),mmap_mode='r')[:nf]
    np.testing.assert_array_equal(ds,stored)
    rng=np.random.default_rng(981)
    changes={}
    for arm in range(2):
        ix=np.arange(len(f));rr=raw.copy();cc=cat.copy();rows=np.flatnonzero(side==arm)
        rr[rows]=rng.normal(size=(len(rows),6));cc[rows]=rng.integers(0,53,size=len(rows))
        for j,n0 in zip(st,n):
            keep=np.flatnonzero(side[j:j+n0]==arm)+j
            ix[keep]=keep[::-1]
        changed,news=query(ix,rr,cc)
        np.testing.assert_array_equal(side,news);np.testing.assert_array_equal(ds[:,1-arm],changed[:,1-arm])
        changes[str(arm)]=dict(modified_rows=len(rows),changed_own_stats=int((ds[:,arm]!=changed[:,arm]).sum()),
                               changed_other_stats=int((ds[:,1-arm]!=changed[:,1-arm]).sum()))
    out=dict(feeds=len(n),rows=len(f),changed=changes,study='Reversed order and replaced entire numeric/categorical context of one side')
    (HERE/'independent_halves.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
