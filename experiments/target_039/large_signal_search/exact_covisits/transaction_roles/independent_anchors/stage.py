"""Independent audience agreement on one of the buyer's own earlier listings."""
import ctypes
from pathlib import Path
import subprocess
import numpy as np
import polars as pl

from ....audience_likelihood.stage import WORK as CONTEXT, BANK, QUERY, raw_dir
from ....audience_likelihood.transfer.stage import WORK as TRANSFER

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-independent-anchors')
def ar(path,key):
    return np.load(path/(key+'.npy'),mmap_mode='r')

def permutation(category,rows,dp,ep):
    deg=np.diff(dp); shown=np.diff(ep)
    valid=np.flatnonzero((rows>=0)&(category>0)&(category<64)&(deg>0))
    def bins(count):
        return np.where(count<=32,count,32+np.floor(np.log2(np.maximum(1,count)))).astype('i4')
    cell=(category[valid].astype('i4')*128+bins(deg[valid]))*128+bins(shown[valid])
    order=np.argsort(cell,kind='stable')
    breaks=np.r_[0,np.flatnonzero(np.diff(cell[order]))+1,len(order)]
    perm=np.full(len(rows),-1,'i4')
    rng=np.random.default_rng(930417)
    for beg,end in zip(breaks[:-1],breaks[1:]):
        if end-beg>=2:
            ids=rng.permutation(valid[order[beg:end]])
            perm[ids]=np.roll(ids,len(ids)//2)
    ix=np.flatnonzero(perm>=0)
    assert np.all(perm[ix]!=ix) and len(np.unique(perm[ix]))==len(ix)
    assert np.array_equal(bins(deg[ix]),bins(deg[perm[ix]])) and np.array_equal(bins(shown[ix]),bins(shown[perm[ix]]))
    assert np.array_equal(category[ix],category[perm[ix]])
    return perm

def query_data(terms,cat):
    keys=pl.read_parquet(QUERY/'witness.parquet',columns=['feed_id','item_id'])
    f=keys['feed_id'].to_numpy();u=np.unique(f)
    feed=[];hid=[];hc=[];cc=[];iid=[];uf=[];uid=[];tm=[]
    for p in raw_dir('val'):
        fk=ar(p,'feed')
        feed.append(fk);uf.append(np.repeat(fk,ar(p,'size')))
        hid.append(ar(p,'hid'));hc.append(ar(p,'hcat'))
        cc.append(ar(p,'cat'));iid.append(ar(p,'iid'));uid.append(ar(p,'uid'));tm.append(ar(p,'timestamp'))
    order=np.argsort(np.concatenate(feed))
    np.testing.assert_array_equal(np.concatenate(feed)[order],u)
    real=np.concatenate(hid)[order];hcat=np.concatenate(hc)[order]
    mapped=np.searchsorted(terms,real).astype('i4').clip(0,len(terms)-1)
    mapped[(terms[mapped]!=real)|(cat[mapped]!=hcat)|(real<=0)]=-1
    source_uid=ar(BANK,'source-uid')
    assert not np.intersect1d(np.concatenate(uid),source_uid).size and np.all(np.diff(source_uid)>0)
    assert ar(BANK,'source-timestamp').max()<np.concatenate(tm).min()
    raw=np.concatenate(iid);rowfeed=np.concatenate(uf)
    order=np.lexsort((raw,rowfeed))
    assert np.array_equal(raw[order],keys['item_id']) and np.array_equal(rowfeed[order],f)
    qt=ar(QUERY,'query_item')
    known=qt>=0
    assert np.array_equal(terms[qt[known]],raw[order][known])
    return mapped,np.ascontiguousarray(np.concatenate(cc)[order])

def main():
    WORK.mkdir(exist_ok=True)
    category=ar(TRANSFER,'category');rows=ar(TRANSFER,'item-row')
    dp=ar(BANK,'demand-ptr');ep=ar(BANK,'shown-ptr')
    perm=permutation(category,rows,dp,ep)
    termvec=np.zeros((len(rows),32),'i1')
    ix=np.flatnonzero(perm>=0);termvec[ix]=ar(CONTEXT,'train-item')[rows[ix]]
    mapped,cc=query_data(ar(QUERY,'terms'),category)
    uid=ar(BANK,'source-uid');half=((uid.astype('u8')*np.uint64(11400714819323198485))>>np.uint64(63)).astype('u1')
    states=ar(CONTEXT,'donor-state')
    present=np.any(states,axis=1).astype('i1')
    out=np.zeros((len(cc),15),'f4')
    vec=[ar(QUERY,'query_off'),ar(QUERY,'query_item'),cc,ar(QUERY,'hist_off'),ar(QUERY,'history'),
         mapped,category,perm,termvec,dp,ar(BANK,'demand-doc'),ep,ar(BANK,'shown-doc'),half,
         ar(CONTEXT,'event-state'),ar(CONTEXT,'event-valid'),present,states,out]
    assert mapped.shape==(14423,128) and cc.max()<64 and cc.min()>=0
    for x in vec:assert x.flags['C_CONTIGUOUS']
    so=WORK/'find.so'
    subprocess.run(['g++','-O3','-march=native','-fopenmp','-shared','-fPIC','-std=c++17',str(HERE/'kernel.cpp'),'-o',str(so)],check=True)
    fn=ctypes.CDLL(str(so)).run
    fn.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*len(vec);fn.restype=None
    print('querying',len(ix),flush=True)
    fn(len(mapped),len(uid),*[ctypes.c_void_p(x.ctypes.data) for x in vec])
    np.save(WORK/'features.npy',out)
    np.savez(WORK/'query.npz',anchors=mapped,category=cc,half=half,perm=perm)
    print('done',out.mean(0),flush=True)

if __name__=='__main__':main()
