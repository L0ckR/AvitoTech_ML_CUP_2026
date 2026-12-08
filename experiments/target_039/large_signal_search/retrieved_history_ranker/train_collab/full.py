"""Resume the eight-field as-of export in the actual first-epoch graph order, sharing each index across workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import numpy as np

from . import export as ex

STATUS = ex.WORK / 'all-progress.json'
FINAL = ex.HERE / 'full.json'


def memory():
    rows=Path('/proc/self/status').read_text().splitlines()
    return {k:round(int(v.split()[0])/1024,1) for k,v in (r.split(':',1) for r in rows) if k in ('VmRSS','VmHWM','RssAnon','RssFile')}


def graph_order():
    # Passing the existing schedule function through a separate process keeps its torch import out of scoring RSS.
    import subprocess,sys
    block='from experiments.target_039.large_signal_search.retrieved_history_ranker.collab_input.continue_graph import schedule; print(*map(int,schedule()[:512]))'
    p=subprocess.run([sys.executable,'-c',block],text=True,stdout=subprocess.PIPE,check=True)
    order=list(map(int,p.stdout.strip().split()));assert sorted(order)==list(range(512))
    return order


def ready(part, state, kernel):
    target=ex.path(part); metadata=target.with_suffix('.json')
    if not metadata.exists():return False
    card=json.loads(metadata.read_text())
    if (not target.is_file() or card['part']!=part or card['source_sha']!=state['sorted_shards_sha']
        or card['kernel_sha']!=kernel or card['native_key_sha256']!=ex.key_digest(part)):
        raise ValueError(f'Incomplete or stale output {part}')
    ex.read_part(part,check_hash=True)
    return True


def single(shard,api,idx,paths,source_sha,kernel_sha):
    start=time.monotonic();u,t,off,i=(ex.arr('train',shard,n) for n in ('uid','timestamp','offset','iid'))
    hf,h=ex.reader(paths,'train',shard)
    raw=np.empty((len(i),len(ex.FIELDS)),dtype='f4'); audit=np.zeros(4,dtype='i8')
    code=api.query(idx,len(u),u,ex.day(t),t,off,i,hf,h,raw,audit)
    if code:raise ValueError(f'Temporal lookup failed in shard {shard} ({code})')
    cumulative = np.empty(len(h) + 1, dtype='i4')
    cumulative[0] = 0
    np.cumsum(h > 0, out=cumulative[1:])
    has = np.diff(cumulative[hf]) > 0
    entry=ex.write(shard,raw,has,source_sha,kernel_sha,time.monotonic()-start,audit)
    return dict(part=shard,rows=len(i),feeds=len(u),seconds=round(time.monotonic()-start,3),bytes=entry['compact_bytes'],
                sha=entry['float32_sha256'])


def run(batch_size,workers,start_offset=0):
    if not 1<=workers<=4 or not workers<=batch_size<=32:raise ValueError('Invalid worker or batch size')
    order=graph_order();state=ex.create();api,kernel=ex.bind();paths=ex.inventory('train');now=time.monotonic()
    with (ex.WORK/'score.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        order_hash=hashlib.sha256(np.array(order,'<i4')).hexdigest()
        previous=json.loads(STATUS.read_text()) if STATUS.exists() else {}
        if previous and (previous['order_sha']!=order_hash or previous['source_sha']!=state['sorted_shards_sha']):
            raise ValueError('Run schedule or source changed')
        done={p for p in order if ready(p,state,kernel)}
        status=dict(order_sha=order_hash,order=order,source_sha=state['sorted_shards_sha'],kernel_sha=kernel,
                    cpu_workers=workers,batch_size=batch_size,ready=sorted(done),n=len(done),preexisting=sorted(done),
                    batches=previous.get('batches',[]),process_pid=os.getpid(),active=None)
        status['resume_seconds']=previous.get('global_seconds',0.0)
        def save():
            status['ready']=sorted(done); status['n']=len(done); status['next_schedule_index']=next((j for j,p in enumerate(order) if p not in done),512)
            status['global_seconds']=round(status['resume_seconds']+time.monotonic()-now,2)
            status['memory_MiB']=memory(); ex.atomic_json(STATUS,status)
        save()
        print('initial',sorted(done),'schedule',order[:16],'512-order SHA',order_hash,flush=True)
        missing=[p for p in order[start_offset:]+order[:start_offset] if p not in done]
        meta=np.memmap(ex.META,dtype='i4',mode='r').reshape(-1,8)
        banks=[np.memmap(f,dtype=t,mode='r') for f,t in ((ex.latest.ITEMS,'i4'),(ex.TYPES,'u1'),(ex.OLD_ITEMS,'i4'),(ex.OLD_TYPES,'u1'))]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for begin in range(0,len(missing),batch_size):
                parts=missing[begin:begin+batch_size];start=time.monotonic()
                terms=np.unique(np.concatenate([ex.arr('train',p,'iid') for p in parts]))
                d=np.concatenate([ex.day(ex.arr('train',p,'timestamp')) for p in parts]);assert terms[0]>0 and len(meta)<1<<24
                idx=api.prepare(terms,len(terms),meta,len(meta),*banks,int(d.min()),int(d.max()))
                group=dict(parts=parts,index_terms=len(terms),index_seconds=round(time.monotonic()-start,3),index_memory_MiB=memory(),rows=[])
                del terms
                status['active']=group;save();print('index',parts[:3],len(parts),group['index_seconds'],group['index_memory_MiB'],flush=True)
                try:
                    tasks={pool.submit(single,p,api,idx,paths,state['sorted_shards_sha'],kernel):p for p in parts}
                    # Wait for all pending workers before dropping the shared read-only index, including on errors.
                    try:
                        for future in as_completed(tasks):
                            entry=future.result();done.add(entry['part']);group['rows'].append(entry);save()
                            print('ready',len(done),'part',entry['part'],'elapsed',status['global_seconds'],'RSS',status['memory_MiB'],flush=True)
                    finally:
                        for task in tasks:
                            if not task.cancelled():task.exception()
                finally:api.close_index(idx)
                group['seconds']=round(time.monotonic()-start,3);status['batches'].append(group);status['active']=None;save()
        if done!=set(range(512)):raise ValueError('Missing output shards')
        compact=[json.loads(ex.path(k).with_suffix('.json').read_text()) for k in order]
        summary={'source_sha':state['sorted_shards_sha'],'schedule_sha':order_hash,'fields':list(ex.FIELDS),
                 'parts':len(compact),'rows':sum(x['rows'] for x in compact),'feeds':sum(x['feeds'] for x in compact),
                 'nonzero_by_field':np.sum([x['rows_nonzero_by_field'] for x in compact],axis=0).tolist(),
                 'compressed_bytes':sum(x['compact_bytes'] for x in compact),'temp_archive_bytes':state['source_bytes'],
                 'receipt_sha':hashlib.sha256(''.join(x['native_key_sha256']+x['float32_sha256'] for x in compact).encode()).hexdigest(),
                 'global_seconds':status['global_seconds'],'configured_parallelism':workers,'batch_size':batch_size,
                 'max_rss_MiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}
        ex.atomic_json(FINAL,summary);return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--workers',type=int,default=3);p.add_argument('--start-offset',type=int,choices=range(512),metavar='0..511',default=0)
    a=p.parse_args();print(json.dumps(run(a.batch_size,a.workers,a.start_offset)),flush=True)
