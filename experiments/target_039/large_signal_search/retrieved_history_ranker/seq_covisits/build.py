"""Compute the three sequence-window covisits from 32 known-buyer train shards for all of official val."""
import ctypes
import hashlib
import json
from pathlib import Path
import resource
import shutil
import subprocess
import tempfile
import time

import numpy as np
import polars as pl

from ..population.build import arr, atomic_json
from ...sequential_transducer.stage import inventory

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-retrieved-history-ranker/seq-covisits')
PARTS=tuple(sorted(np.random.default_rng(63921).choice(512,32,replace=False).tolist()))
FIELDS=('seq_cv_invd20','seq_cv_pop','seq_cv_norm','within20_recent32_audit')
I4=np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
F4=np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS')
I8=np.ctypeslib.ndpointer(np.int64, flags='C_CONTIGUOUS')
INT, PTR=ctypes.c_int,ctypes.c_void_p


def reader(paths,split,k):
    raw=pl.read_parquet(paths[k],columns=['feed_id','history__item_id'],parallel='none',low_memory=True)
    np.testing.assert_array_equal(raw['feed_id'].to_numpy(),arr(split,k,'feed'))
    col=raw['history__item_id']
    lens=col.list.len().fill_null(0).to_numpy()
    if lens.max(initial=0)>256:raise ValueError('history exceeds 256')
    ends=np.empty(len(lens)+1,'i4');ends[0]=0;np.cumsum(lens,dtype='i4',out=ends[1:])
    seq=col.filter(pl.Series(lens>0)).explode()
    if seq.null_count():raise ValueError('null item in nonempty history')
    return ends,np.ascontiguousarray(seq.to_numpy(),dtype='i4')


def library():
    source=HERE/'index.cpp'; digest=hashlib.sha256(source.read_bytes()).hexdigest()
    dll=WORK/f'lookup-{digest[:16]}.so'
    if not dll.exists():
        with tempfile.TemporaryDirectory(dir=WORK) as temp:
            dest=Path(temp)/'lookup.so'
            subprocess.run(['c++','-std=c++17','-O2','-shared','-fPIC',str(source),'-o',str(dest)],check=True)
            dest.replace(dll)
    api=ctypes.CDLL(str(dll))
    api.new_index.argtypes=[I4,INT];api.new_index.restype=PTR
    api.free_index.argtypes=[PTR];api.free_index.restype=None
    api.append.argtypes=[PTR,I4,INT,I4,I4,I4,I4,I4];api.append.restype=None
    api.finalize.argtypes=[PTR];api.finalize.restype=None
    api.query.argtypes=[PTR,INT,I4,I4,I4,I4,I4,I4,F4,I8];api.query.restype=None
    return api,digest


def stage():
    WORK.mkdir(exist_ok=True,parents=True)
    if shutil.disk_usage(WORK).free<300*2**20:raise OSError('Space for validation input columns')
    start=time.monotonic()
    valpaths=inventory('val');trainpaths=inventory('train')
    candidate=np.unique(np.concatenate([arr('val',k,'iid') for k in sorted(valpaths)]))
    candidate=candidate[candidate>0].astype('i4',copy=False)
    val_start=min(int(arr('val',k,'timestamp').min()) for k in valpaths)
    latest=np.zeros(1<<22,'u8')
    for k in PARTS:
        u,t,f=(arr('train',k,s) for s in ('uid','timestamp','feed'))
        if u.max()>=len(latest) or t.max()>=val_start:raise ValueError('Invalid donor boundaries')
        key=(t.astype('u8')<<32)|f.astype('u4')
        np.maximum.at(latest,u,key)
    api,digest=library(); idx=api.new_index(candidate,len(candidate))
    total_sources=total_events=0;last=0
    audit=np.zeros(3,'i8');rows=feeds=0; arrays_hash=hashlib.sha256()
    try:
        for k in PARTS:
            u,t,f=(arr('train',k,s) for s in ('uid','timestamp','feed'))
            selected=np.flatnonzero((u>0)&(latest[u]==((t.astype('u8')<<32)|f.astype('u4')))).astype('i4')
            off,h=reader(trainpaths,'train',k)
            api.append(idx,selected,len(selected),u,t,f,off,h)
            last=max(last,int(t[selected].max(initial=0)))
            total_sources+=len(selected);total_events+=int(np.diff(off)[selected].astype('i8').sum())
        if total_sources!=int((latest[1:]>0).sum()):raise ValueError('Donor roster contains duplicate owners')
        api.finalize(idx)
        for k in sorted(valpaths):
            u,t,f,co,i=(arr('val',k,s) for s in ('uid','timestamp','feed','offset','iid'))
            off,h=reader(valpaths,'val',k);v=np.zeros((len(i),len(FIELDS)),'f4')
            api.query(idx,len(f),u,t,co,i,off,h,v,audit)
            if not np.isfinite(v).all() or (v<0).any():raise ValueError('invalid source values')
            np.testing.assert_allclose(v[:,2],v[:,0]/np.sqrt(1+v[:,1]),rtol=2e-7,atol=1e-12)
            if np.any((v[:,3]>0)&(v[:,0]==0)):raise ValueError('lost near-window witness')
            arrays_hash.update(v.tobytes())
            with tempfile.NamedTemporaryFile(dir=WORK,delete=False) as temp:
                np.save(temp,v); dest=Path(temp.name)
            dest.replace(WORK/f'val-{k:03d}.npy')
            rows+=len(i);feeds+=len(u)
        if (feeds,rows)!=(14423,1389971):raise ValueError('incomplete official val')
    finally:
        api.free_index(idx)
    report=dict(donor_parts=PARTS,selection_seed=63921,query_split='val',query_parts=len(valpaths),
                features=FIELDS,query_feeds=feeds,query_rows=rows,query_distinct_items=len(candidate),
                train_distinct_donors=total_sources,source_history_events=total_events,latest_donor_time=last,
                earliest_query_time=val_start,excluded_own_occurrences=int(audit[0]),
                excluded_future_or_tied=int(audit[1]),rows_with_eligible_occurrences_beyond_cap=int(audit[2]),
                native_sha256=digest,feature_sha256=arrays_hash.hexdigest(),seconds=time.monotonic()-start,
                process_peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    atomic_json(HERE/'build.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':stage()
