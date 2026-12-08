"""Candidate features and semantic neighborhoods of the entire pre-impression menu."""
import numpy as np
import polars as pl
from scipy.sparse import csr_matrix
from .data import WORK,ARCHIVE,Shard,parts,vectors,get_features,NF,write


def main():
    WORK.mkdir(exist_ok=True)
    source=np.load(ARCHIVE);f=source['f'];i=source['i'];off=source['off'];feeds=f[off[:-1]]
    pl.DataFrame({'feed_id':f,'item_id':i}).write_parquet(WORK/'val-keys.parquet')
    X=np.lib.format.open_memmap(WORK/'val-X.npy',mode='w+',dtype='f4',shape=(len(f),NF))
    cat=np.empty(len(f),'i2');size=np.empty(len(f),'i2')
    by_feed=[None]*len(feeds)
    counts=np.zeros(len(f),'i4')
    bank=vectors('val')
    for part in parts('val'):
        sh=Shard('val',part)
        for g,key in enumerate(sh.feed):
            j=np.searchsorted(feeds,key);assert feeds[j]==key and by_feed[j] is None
            out=slice(off[j],off[j+1]);raw=slice(sh.offset[g],sh.offset[g+1])
            idx=np.argsort(sh.iid[raw]);np.testing.assert_array_equal(sh.iid[raw][idx],i[out])
            v,item,cc=get_features(sh,g,idx,bank)
            X[out]=v;cat[out]=cc;size[out]=len(v)
            adjacent=(item@item.T>=.85)&(cc[:,None]==cc[None,:]);np.fill_diagonal(adjacent,False)
            counts[out]=adjacent.sum(1);by_feed[j]=(np.nonzero(adjacent)[1]+off[j]).astype('i4')
    assert all(v is not None for v in by_feed)
    X.flush();np.save(WORK/'val-cat.npy',cat)
    indices=np.concatenate(by_feed);ptr=np.r_[0,counts.cumsum(dtype='i4')].astype('i4')
    assert ptr[-1]==len(indices)
    np.save(WORK/'neighbor-index.npy',indices);np.save(WORK/'neighbor-ptr.npy',ptr)
    write('official-roster',dict(rows=len(f),feeds=len(feeds),directed_pairs=len(indices),rows_with_one=int((counts>0).sum()),
                                rows_with_three=int((counts>=3).sum()),max_neighbors=int(counts.max())))


def contrast(s):
    ptr=np.load(WORK/'neighbor-ptr.npy');ind=np.load(WORK/'neighbor-index.npy',mmap_mode='r')
    n=np.diff(ptr)
    mat=csr_matrix((np.ones(len(ind),'f4'),ind,ptr),shape=(len(n),len(n)))
    return (n*s-(mat@s))/(n+3.)


if __name__=='__main__':main()
