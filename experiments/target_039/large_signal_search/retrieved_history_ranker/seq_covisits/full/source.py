"""Materialize only the latest train history of each known buyer, with resumable per-shard commits."""
import hashlib
import fcntl
import json
from pathlib import Path
import shutil
import time

import numpy as np

from ..build import arr, atomic_json, inventory, reader

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-retrieved-history-ranker/seq-covisits-full')
ITEMS=WORK/'source-items.i4'
META=WORK/'source-meta.i4'
CARD=WORK/'source.json'
LIMIT=3*2**30
FIELDS=('owner','timestamp','feed','offset','length')


def disk_guard(extra):
    used=sum(p.stat().st_size for p in WORK.iterdir() if p.is_file())
    if used+extra>LIMIT or shutil.disk_usage(WORK).free<extra+2**30:
        raise OSError('Sequence pilot disk budget or minimum free space exhausted')


def roster(train):
    latest=np.zeros(1<<22,'u8')
    last=0
    for k in sorted(train):
        u,t,f=(arr('train',k,s) for s in ('uid','timestamp','feed'))
        if u.min()<0 or u.max()>=len(latest) or f.min()<0:raise ValueError('Invalid native donor IDs')
        np.maximum.at(latest,u,(t.astype('u8')<<32)|f.astype('u4'))
        last=max(last,int(t.max()))
    latest[0]=0
    return latest,last


def source():
    WORK.mkdir(exist_ok=True,parents=True)
    with (WORK/'source.lock').open('a') as locked:
        fcntl.flock(locked,fcntl.LOCK_EX)
        return build_source()


def build_source():
    train=inventory('train')
    stamp=[(k,train[k].stat().st_size,train[k].stat().st_mtime_ns) for k in sorted(train)]
    stamp_sha=hashlib.sha256(json.dumps(stamp).encode()).hexdigest()
    latest,last=roster(train)
    sha=hashlib.sha256(latest.tobytes()).hexdigest()
    if CARD.exists():
        report=json.loads(CARD.read_text())
        if report['roster_sha256']!=sha or report['raw_stamp_sha256']!=stamp_sha:raise ValueError('Stale source tables')
        if report['source_events']*4!=ITEMS.stat().st_size or report['source_donors']*len(FIELDS)*4!=META.stat().st_size:
            raise ValueError('Incomplete donor arrays')
        return report
    statefile=WORK/'source-progress.json'
    if statefile.exists():
        state=json.loads(statefile.read_text())
        if (state['roster_sha256'],state['raw_stamp_sha256'])!=(sha,stamp_sha):raise ValueError('Wrong resume roster')
    else:
        state=dict(roster_sha256=sha,raw_stamp_sha256=stamp_sha,parts=0,source_events=0,source_donors=0,records=[],seconds=0.)
    start=time.monotonic(); prior_sec=state['seconds']
    # After an interruption only the uncommitted tail of a file may be overwritten.
    for path,nbytes in [(ITEMS,4*state['source_events']),(META,4*len(FIELDS)*state['source_donors'])]:
        path.touch(exist_ok=True)
        if path.stat().st_size<nbytes:raise ValueError('Source file shorter than committed prefix')
        if path.stat().st_size>nbytes:
            with path.open('r+b') as file:file.truncate(nbytes)
    with ITEMS.open('ab') as io,META.open('ab') as mo:
        for k in range(state['parts'],len(train)):
            u,t,f=(arr('train',k,s) for s in ('uid','timestamp','feed'))
            use=(u>0)&(latest[u]==((t.astype('u8')<<32)|f.astype('u4')))
            off,h=reader(train,'train',k);lens=np.diff(off);n=lens[use]
            items=h[np.repeat(use,lens)]
            block=np.empty((int(use.sum()),len(FIELDS)),dtype='i4')
            block[:,0]=u[use];block[:,1]=t[use];block[:,2]=f[use];block[:,4]=n
            block[:,3]=state['source_events']+np.cumsum(n,dtype='i8')-n
            if len(items)!=n.astype('i8').sum() or state['source_events']+len(items)>=np.iinfo('i4').max:
                raise ValueError('Corrupt history offsets')
            disk_guard(items.nbytes+block.nbytes)
            items.tofile(io);block.tofile(mo);io.flush();mo.flush()
            state['source_events']+=len(items);state['source_donors']+=len(block);state['parts']=k+1
            state['records'].append([len(block),len(items),hashlib.sha256(block.tobytes()+items.tobytes()).hexdigest()])
            state['seconds']=prior_sec+time.monotonic()-start
            atomic_json(statefile,state)
            if (k+1)%64==0:print('source',k+1,state['source_donors'],state['source_events'],int(state['seconds']),flush=True)
    if np.count_nonzero(latest)!=state['source_donors']:raise ValueError('Source has repeated or missing owners')
    report=dict(state,source_fields=FIELDS,latest_train_timestamp=last,
                bytes=ITEMS.stat().st_size+META.stat().st_size,
                sha256_of_per_shard_digests=hashlib.sha256(json.dumps(state['records']).encode()).hexdigest())
    atomic_json(CARD,report);return report


if __name__=='__main__':
    d=source();print('complete',d['source_donors'],d['source_events'],d['bytes'],flush=True)
