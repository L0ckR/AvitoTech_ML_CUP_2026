"""Score all official validation rows from the 512-shard train-only history archive with a mapped source."""
import argparse
import ctypes
import fcntl
import hashlib
import json
from pathlib import Path
import resource
import tempfile
import time

import numpy as np

from ..build import arr,atomic_json,FIELDS,I4,INT,inventory,library,PTR,reader
from .source import CARD,HERE,ITEMS,META,WORK,disk_guard,source


def scores(split='val'):
    WORK.mkdir(exist_ok=True,parents=True)
    with (WORK/f'{split}.lock').open('a') as locked:
        fcntl.flock(locked,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return run(split)


def run(split):
    start=time.monotonic()
    state=source()
    paths=inventory(split)
    cand=np.unique(np.concatenate([arr(split,k,'iid') for k in sorted(paths)]))
    cand=cand[cand>0].astype('i4',copy=False)
    first=min(int(arr(split,k,'timestamp').min()) for k in paths)
    if state['latest_train_timestamp']>=first:raise ValueError('Train source includes later snapshots')
    meta=np.memmap(META,dtype='i4',mode='r',shape=(state['source_donors'],5))
    items=np.memmap(ITEMS,dtype='i4',mode='r',shape=(state['source_events'],))
    if meta[:,0].min()<=0 or np.unique(meta[:,0]).size!=len(meta):raise ValueError('Invalid donor owners')
    if len(meta)>=(1<<24) or not np.array_equal(meta[:-1,3]+meta[:-1,4],meta[1:,3]) or meta[-1,3]+meta[-1,4]!=len(items):
        raise ValueError('Invalid event spans')
    api,native_sha=library()
    api.attach_sources.argtypes=[PTR,INT,I4,I4];api.attach_sources.restype=None
    idx=api.new_index(cand,len(cand)); arrays_hash=hashlib.sha256(); rows=feeds=0
    audit=np.zeros(3,dtype='i8')
    try:
        api.attach_sources(idx,len(meta),meta,items);api.finalize(idx)
        tindex=time.monotonic()-start
        print('indexed',len(meta),len(items),round(tindex,2),flush=True)
        for k in sorted(paths):
            u,t,f,co,i=(arr(split,k,s) for s in ('uid','timestamp','feed','offset','iid'))
            off,h=reader(paths,split,k);v=np.zeros((len(i),len(FIELDS)),'f4')
            api.query(idx,len(f),u,t,co,i,off,h,v,audit)
            if not np.isfinite(v).all() or (v<0).any() or v[:,1].max()>3000:
                raise ValueError('Invalid sequence counts')
            np.testing.assert_allclose(v[:,2],v[:,0]/np.sqrt(1+v[:,1]),rtol=2e-7,atol=1e-12)
            if np.any((v[:,3]>0)&(v[:,0]==0)):raise ValueError('Inconsistent recent anchor witness')
            arrays_hash.update(v.tobytes());disk_guard(v.nbytes+128)
            with tempfile.NamedTemporaryFile(dir=WORK,delete=False) as tmp:
                np.save(tmp,v);dest=Path(tmp.name)
            dest.replace(WORK/f'{split}-{k:03d}.npy'); rows+=len(i); feeds+=len(f)
            if (k+1)%16==0:print('scored',k+1,rows,round(time.monotonic()-start,2),flush=True)
        expected={'val':(14423,1389971),'test':(28595,2904806)}[split]
        if (feeds,rows)!=expected:raise ValueError('Incomplete requested split')
    finally:api.free_index(idx)
    report=dict(donor_parts=512,donor_card=str(CARD),donor_shard_digest=state['sha256_of_per_shard_digests'],
                query_split=split,query_parts=len(paths),features=FIELDS,query_feeds=feeds,query_rows=rows,
                query_distinct_items=len(cand),train_distinct_donors=len(meta),source_history_events=len(items),
                latest_donor_time=int(meta[:,1].max()),earliest_query_time=first,excluded_own_occurrences=int(audit[0]),
                excluded_future_or_tied=int(audit[1]),rows_with_eligible_occurrences_beyond_cap=int(audit[2]),
                native_sha256=native_sha,feature_sha256=arrays_hash.hexdigest(),index_seconds=tindex,
                seconds=time.monotonic()-start,source_write_seconds=state['seconds'],persistent_source_bytes=state['bytes'],
                total_workspace_bytes=sum(p.stat().st_size for p in WORK.iterdir() if p.is_file()),
                process_peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    atomic_json(HERE/('build.json' if split=='val' else 'build-test.json'),report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    prs=argparse.ArgumentParser(description=__doc__);prs.add_argument('--split',choices=('val','test'),default='val')
    scores(prs.parse_args().split)
