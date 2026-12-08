"""Stream private donor snapshots in bounded shard windows; count training-only vocabulary."""
import ctypes
import json
import subprocess
from pathlib import Path
import numpy as np
from ..id_residual_pilot import run as source

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-retrieved-history-ranker/behavioral-item2vec')
VOCAB=1_000_000
DIM=24
SEED=20261121
PTR=ctypes.c_void_p
INT=ctypes.c_int
UNIVERSE=int(json.loads((source.WORK.parent/'population/history.json').read_text())['maxid'])+1


def donors():
    card=source.read(source.source.CARD)
    types=source.read(source.typed.CARD)
    if types['items_archive_sha256']!=card['sha256_of_per_shard_digests']:
        raise ValueError('Typed and untyped donor manifests differ')
    md=np.memmap(source.source.META,'i4','r').reshape(-1,5)
    excluded=np.unique(np.concatenate([source.arr(s,k,'uid') for s in ('val','test') for k in range(64)]))
    earliest=min(int(source.arr(s,k,'timestamp').min()) for s in ('val','test') for k in range(64))
    assert md[:,1].max()<earliest and len(np.unique(md[:,0]))==len(md)
    assert source.source.ITEMS.stat().st_size==4*card['source_events'] and source.typed.TYPES.stat().st_size==card['source_events']
    usable=(md[:,0]>0)&~np.isin(md[:,0],excluded)
    uid=md[:,0].astype('u4')
    hashed=(uid ^ (uid>>16))*np.uint32(0x7feb352d)
    hashed=(hashed ^ (hashed>>15))*np.uint32(0x846ca68b)
    held=((hashed ^ (hashed>>16))%32)==0
    role=np.where(usable, np.where(held,2,1),0).astype('u1')
    spans=np.r_[0,np.cumsum([r[0] for r in card['records']])]
    assert len(spans)==513 and spans[-1]==len(md)
    return md,role,spans,dict(source_manifest=source.digest(source.source.CARD),
        type_manifest=source.digest(source.typed.CARD),latest_train=int(md[:,1].max()),earliest_official=earliest,
        fit_buyers=int((role==1).sum()),held_buyers=int((role==2).sum()),excluded=int((role==0).sum()))


def shard(metadata,k,role_id):
    md,role,span,_=metadata
    lo,hi=span[k:k+2]
    b=np.array(md[lo:hi])
    feeds=source.arr('train',k,'feed')
    order=np.argsort(feeds)
    local=order[np.searchsorted(feeds[order],b[:,2])].astype('i4')
    np.testing.assert_array_equal(feeds[local],b[:,2])
    np.testing.assert_array_equal(source.arr('train',k,'uid')[local],b[:,0])
    local[role[lo:hi]!=role_id]=-1
    first=int(b[0,3]); end=int(b[-1,3]+b[-1,4])
    b[:,3]-=first
    if len(b)>1 and not np.array_equal(b[1:,3],b[:-1,3]+b[:-1,4]):
        raise ValueError('Non-contiguous source events')
    items=np.fromfile(source.source.ITEMS,'i4',count=end-first,offset=4*first)
    kinds=np.fromfile(source.typed.TYPES,'u1',count=end-first,offset=first)
    return b,items,kinds,local,source.arr('train',k,'hsource')


def library(name):
    cpp=HERE/(name+'.cpp')
    lib=WORK/(name+'-'+source.digest(cpp)[:16]+'.so')
    if not lib.exists():
        subprocess.run(['g++','-O3','-march=native','-std=c++17','-fPIC','-shared',str(cpp),'-o',str(lib)],check=True)
    return ctypes.CDLL(str(lib))


def addr(x):
    return x.ctypes.data if x is not None else None


def main():
    WORK.mkdir(exist_ok=True,parents=True)
    meta=donors()
    fn=library('count').count_targets
    fn.argtypes=[INT]+[PTR]*6+[INT,PTR];fn.restype=INT
    counts=np.zeros(UNIVERSE,'u4')
    stats=np.zeros(4,'i8')
    for part in range(512):
        arrays=shard(meta,part,1)
        rc=fn(len(arrays[0]),*map(addr,arrays),addr(counts),UNIVERSE,addr(stats))
        if rc:raise ValueError((part,rc))
        if (part+1)%64==0:print('vocab',part+1,stats.tolist(),flush=True)
    assert stats[0]==meta[3]['fit_buyers'] and int(counts.sum())==stats[3]
    histogram=np.zeros(65536,'i8')
    for lo in range(0,UNIVERSE,1_000_000):
        chunks=np.minimum(counts[lo:lo+1_000_000],65535)
        histogram+=np.bincount(chunks,minlength=len(histogram))
    above=np.cumsum(histogram[::-1])[::-1]
    cutoff=max(4,int(np.flatnonzero(above>=VOCAB)[-1])) if above[4]>=VOCAB else 4
    more=[]; boundary=[]
    for lo in range(0,UNIVERSE,1_000_000):
        v=counts[lo:lo+1_000_000]
        more.append((lo+np.flatnonzero(v>cutoff)).astype('i4'))
        boundary.append((lo+np.flatnonzero(v==cutoff)).astype('i4'))
    more=np.concatenate(more)
    ids=np.sort(np.r_[more,np.concatenate(boundary)[:VOCAB-len(more)]])
    freq=counts[ids]
    np.savez(WORK/'vocab.npz',ids=ids,counts=freq)
    report=meta[3]|dict(universe=UNIVERSE,vocab=len(ids),cutoff=cutoff,count_pass=stats.tolist(),vocab_target_events=int(freq.sum()),vocab_sha256=source.digest(WORK/'vocab.npz'),protocol_sha256=source.digest(HERE/'protocol.md'))
    (WORK/'vocab.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    main()
