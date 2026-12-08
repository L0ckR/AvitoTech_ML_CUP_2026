"""Persist the extra historical snapshots needed for day-as-of training, reusing global last snapshots."""
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import polars as pl

from ..event_counts.source import TYPES, source as typed_source
from ..population.build import arr,atomic_json
from ..seq_covisits.full import source as global_source

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-retrieved-history-ranker/train-collab')
META=WORK/'snapshot-windows.i4'
OLD_ITEMS=WORK/'prior-items.i4'
OLD_TYPES=WORK/'prior-types.u1'
CARD=WORK/'source.json'
NATIVE_FIELDS=('owner','timestamp','feed_id','offset','length','archive','from_moscow_day','through_moscow_day')
LIMIT=int(2.5*2**30)


def day(times):
    return ((np.asarray(times,dtype='i8')+10800)//86400).astype('i4')


def disk_guard(extra):
    written=sum(p.stat().st_size for p in WORK.rglob("*") if p.is_file())
    if written+extra>LIMIT or shutil.disk_usage(WORK).free<extra+1*2**30:
        raise OSError('Train as-of pilot disk budget exhausted')


def windows(paths):
    owners=np.concatenate([arr('train',k,'uid') for k in sorted(paths)])
    times=np.concatenate([arr('train',k,'timestamp') for k in sorted(paths)])
    feeds=np.concatenate([arr('train',k,'feed') for k in sorted(paths)])
    days=day(times)
    known=np.flatnonzero(owners>0)
    order=known[np.lexsort((feeds[known],times[known],owners[known]))]
    end_group=np.r_[(owners[order[1:]]!=owners[order[:-1]]) | (days[order[1:]]!=days[order[:-1]]),True]
    chosen=order[end_group]
    owner_changes=np.r_[owners[chosen[1:]]!=owners[chosen[:-1]],True]
    last_day=np.full(len(owners),-1,'i4')
    next_days=np.r_[days[chosen[1:]],np.int32(0)]
    last_day[chosen]=np.where(owner_changes,np.iinfo('i4').max,next_days)
    if not np.all(days[chosen]<last_day[chosen]):raise ValueError('Overlapping or reversed donor intervals')
    return last_day,dict(known_rows=len(known),known_buyer_days=len(chosen),known_buyers=int(owner_changes.sum()),
                         min_day=int(days.min()),max_day=int(days.max()))


def create():
    WORK.mkdir(parents=True,exist_ok=True)
    with (WORK/'source.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return build()


def build():
    start=time.monotonic()
    latest=global_source.source();typed=typed_source()
    signatures=dict(latest=latest['sha256_of_per_shard_digests'],types=typed['sha256_of_shard_digests'],
                    raw_stamp=latest['raw_stamp_sha256'])
    if CARD.is_file():
        result=json.loads(CARD.read_text())
        if result['sources']!=signatures:raise ValueError('Historical window sources changed')
        for p,n in [(META,4*8*result['snapshots']),(OLD_ITEMS,4*result['prior_events']),(OLD_TYPES,result['prior_events'])]:
            if p.stat().st_size!=n:raise ValueError('Incomplete temporal source archive')
        return result
    paths=global_source.inventory('train');enddays,roster=windows(paths)
    gm=np.memmap(global_source.META,dtype='i4',mode='r').reshape(-1,5)
    lookup=np.full(int(gm[:,0].max())+1,-1,'i4');lookup[gm[:,0]]=np.arange(len(gm),dtype='i4')
    state_path=WORK/'source-progress.json'
    if state_path.exists():
        state=json.loads(state_path.read_text())
        if state['sources']!=signatures or state['roster']!=roster:raise ValueError('Resume sources changed')
    else:
        state=dict(sources=signatures,roster=roster,parts=0,raw_feeds=0,snapshots=0,prior_snapshots=0,prior_events=0,
                   retained_final=0,records=[],seconds=0.)
    prior=state['seconds']
    for p,n in [(META,32*state['snapshots']),(OLD_ITEMS,4*state['prior_events']),(OLD_TYPES,state['prior_events'])]:
        p.touch(exist_ok=True)
        if p.stat().st_size<n:raise ValueError('Truncated donor file')
        if p.stat().st_size>n:
            with p.open('r+b') as file:file.truncate(n)
    with META.open('ab') as mf,OLD_ITEMS.open('ab') as oi,OLD_TYPES.open('ab') as ot:
        for k in range(state['parts'],len(paths)):
            u,t,f=(arr('train',k,s) for s in ('uid','timestamp','feed'))
            end=enddays[state['raw_feeds']:state['raw_feeds']+len(u)];keep=np.flatnonzero(end>=0)
            g=lookup[u[keep]];assert np.all(g>=0)
            is_latest=gm[g,2]==f[keep]
            prev=keep[~is_latest]
            df=pl.read_parquet(paths[k],columns=['feed_id','history__item_id','history__event_type'],
                               low_memory=True,parallel='none')
            np.testing.assert_array_equal(df['feed_id'].to_numpy(),f);filter_old=np.zeros(len(u),bool);filter_old[prev]=True
            ci,ct=df['history__item_id'],df['history__event_type'];lens=ci.list.len().fill_null(0).to_numpy()
            np.testing.assert_array_equal(lens,ct.list.len().fill_null(0).to_numpy())
            np.testing.assert_array_equal(lens[keep[is_latest]],gm[g[is_latest],4])
            np.testing.assert_array_equal(t[keep[is_latest]],gm[g[is_latest],1])
            sel=pl.Series(filter_old&(lens>0))
            hi,ht=ci.filter(sel).explode(),ct.filter(sel).explode()
            if hi.null_count() or ht.null_count():raise ValueError('Null historical event')
            vi=np.ascontiguousarray(hi.to_numpy(),dtype='i4');vt=np.ascontiguousarray(ht.to_numpy(),dtype='u1')
            if len(vi)!=len(vt) or len(vi)!=lens[prev].astype('i8').sum() or np.any((vt<1)|(vt>10)):
                raise ValueError('Raw earlier history/type mismatch')
            block=np.empty((len(keep),8),'i4')
            block[:,0]=u[keep];block[:,1]=t[keep];block[:,2]=f[keep];block[:,4]=lens[keep]
            block[:,5]=~is_latest;block[:,6]=day(t[keep])+1;block[:,7]=end[keep]
            block[is_latest,3]=gm[g[is_latest],3]
            block[~is_latest,3]=state['prior_events']+np.cumsum(lens[prev],dtype='i8')-lens[prev]
            if state['prior_events']+len(vi)>=np.iinfo('i4').max:raise ValueError('Historical archive overflow')
            disk_guard(vi.nbytes+vt.nbytes+block.nbytes)
            block.tofile(mf);vi.tofile(oi);vt.tofile(ot);mf.flush();oi.flush();ot.flush()
            label=hashlib.sha256();label.update(block);label.update(vi);label.update(vt)
            state['records'].append([len(block),len(prev),len(vi),label.hexdigest()])
            state['raw_feeds']+=len(u);state['snapshots']+=len(block);state['prior_snapshots']+=len(prev)
            state['prior_events']+=len(vi);state['retained_final']+=int(is_latest.sum())
            state['parts']=k+1;state['seconds']=prior+time.monotonic()-start;atomic_json(state_path,state)
            if (k+1)%128==0:print('source',k+1,state['prior_snapshots'],state['prior_events'],round(state['seconds'],1),flush=True)
    if state['retained_final']!=len(gm) or state['snapshots']!=roster['known_buyer_days'] or state['raw_feeds']!=len(enddays):
        raise ValueError('Missing final owner or earlier owner-day')
    result=dict(state,metadata_fields=NATIVE_FIELDS,sorted_shards_sha=hashlib.sha256(json.dumps(state['records']).encode()).hexdigest(),
                source_bytes=META.stat().st_size+OLD_ITEMS.stat().st_size+OLD_TYPES.stat().st_size)
    atomic_json(CARD,result);return result


if __name__=='__main__':
    v=create();print('complete',v['snapshots'],v['prior_snapshots'],v['prior_events'],v['source_bytes'],flush=True)
