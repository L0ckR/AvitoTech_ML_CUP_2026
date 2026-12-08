"""Align official event types with the proven latest-known-buyer train history index."""
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import polars as pl

from ..population.build import arr,atomic_json
from ..seq_covisits.full import source as history

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-retrieved-history-ranker/event-counts')
TYPES=WORK/'source-types.u1'
CARD=WORK/'typed-source.json'
LIMIT=int(2.5*2**30)


def disk_guard(extra):
    used=sum(p.stat().st_size for p in WORK.iterdir() if p.is_file())
    if used+extra>LIMIT or shutil.disk_usage(WORK).free<extra+1*2**30:
        raise OSError('Typed history budget exceeded')


def source():
    WORK.mkdir(exist_ok=True,parents=True)
    with (WORK/'typed-source.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return stage()


def stage():
    catalog=history.source()
    signature=catalog['sha256_of_per_shard_digests'];stamp=catalog['raw_stamp_sha256']
    if CARD.exists():
        result=json.loads(CARD.read_text())
        if (result['items_archive_sha256'],result['input_stamp'],result['events'])!=(signature,stamp,TYPES.stat().st_size):
            raise ValueError('Persistent type archive provenance differs')
        return result
    start=time.monotonic();train=history.inventory('train')
    meta=np.memmap(history.META,dtype='i4',mode='r').reshape(-1,5)
    counts=np.asarray([r[0] for r in catalog['records']],dtype='i8')
    spans=np.r_[0,np.cumsum(counts)]
    progress=WORK/'types-progress.json'
    if progress.exists():
        card=json.loads(progress.read_text())
        if (card['items_archive_sha256'],card['input_stamp'])!=(signature,stamp):raise ValueError('Typed resume source changed')
    else:
        card=dict(items_archive_sha256=signature,input_stamp=stamp,parts=0,events=0,type_counts=[0]*10,seconds=0.,records=[])
    prior=card['seconds']
    TYPES.touch(exist_ok=True)
    if TYPES.stat().st_size<card['events']:raise ValueError('Truncated typed prefix')
    with TYPES.open('r+b') as target:
        target.truncate(card['events']);target.seek(0,2)
        for k in range(card['parts'],512):
            frame=pl.read_parquet(train[k],columns=['feed_id','history__event_type'],parallel='none',low_memory=True)
            feed=frame['feed_id'].to_numpy();np.testing.assert_array_equal(feed,arr('train',k,'feed'))
            md=meta[spans[k]:spans[k+1]]
            order=np.argsort(feed);indices=order[np.searchsorted(feed[order],md[:,2])]
            np.testing.assert_array_equal(feed[indices],md[:,2])
            if len(indices)>1 and np.any(indices[1:]<=indices[:-1]):raise ValueError('History archive order mismatch')
            col=frame['history__event_type'];lens=col.list.len().fill_null(0).to_numpy()
            np.testing.assert_array_equal(lens[indices],md[:,4])
            kept=np.zeros(len(feed),bool);kept[indices]=True
            flat=col.filter(pl.Series((lens>0)&kept)).explode()
            if flat.null_count():raise ValueError('Missing event kind in known history')
            vals=flat.to_numpy()
            if len(vals)!=catalog['records'][k][1] or vals.min(initial=1)<1 or vals.max(initial=10)>10:
                raise ValueError('Raw type column out of range or misaligned')
            vals=np.ascontiguousarray(vals,dtype='u1')
            # Verify event order as well as length on a deterministic sample of native 128-event prefixes.
            off=np.r_[0,np.cumsum(md[:,4],dtype='i8')]
            old=arr('train',k,'htype')
            for j in range(0,len(indices),257):
                n=min(128,int(md[j,4]));np.testing.assert_array_equal(vals[off[j]:off[j]+n],old[indices[j],:n])
            if len(md) and md[0,3]!=card['events']:raise ValueError('Raw type and item base offsets differ')
            disk_guard(vals.nbytes)
            vals.tofile(target);target.flush()
            card['parts']=k+1;card['events']+=len(vals)
            card['type_counts']=(np.asarray(card['type_counts'],dtype='i8')+np.bincount(vals,minlength=11)[1:11]).tolist()
            card['records'].append(hashlib.sha256(vals.tobytes()).hexdigest())
            card['seconds']=prior+time.monotonic()-start;atomic_json(progress,card)
            if (k+1)%128==0:print('types',k+1,card['events'],round(card['seconds'],1),flush=True)
    if card['events']!=catalog['source_events'] or sum(card['type_counts'])!=card['events']:raise ValueError('Typed event total differs')
    result=dict(card,sha256_of_shard_digests=hashlib.sha256(json.dumps(card['records']).encode()).hexdigest())
    atomic_json(CARD,result);return result


if __name__=='__main__':
    info=source();print('complete',info['events'],info['seconds'],flush=True)
