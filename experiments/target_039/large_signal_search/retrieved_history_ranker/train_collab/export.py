"""Eight causal original-style inputs for arbitrary full train shards, grouped by their actual Moscow day."""
import argparse
import base64
import ctypes
import fcntl
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import tempfile
import time

import numpy as np
import polars as pl

from .source import CARD,HERE,WORK,META,OLD_ITEMS,OLD_TYPES,create,day,disk_guard
from ..event_counts.build import U1
from ..event_counts.source import TYPES
from ..seq_covisits.build import I4,INT,PTR,F4,I8,arr,atomic_json,inventory,reader
from ..seq_covisits.full import source as latest

FIELDS=('seq_cv_invd20','seq_cv_pop','seq_cv_norm','luo_count_total',*(f'luo_count_type{k}' for k in range(1,5)))
STORED=(FIELDS[0],'norm_ulp',*FIELDS[3:])
PILOT=(264,335)


def bind():
    path=HERE/'window.cpp';sha=hashlib.sha256(path.read_bytes()).hexdigest();dll=WORK/f'window-{sha[:16]}.so'
    if not dll.exists():
        with tempfile.TemporaryDirectory(dir=WORK) as folder:
            dest=Path(folder)/'index.so'
            subprocess.run(['c++','-std=c++17','-O2','-shared','-fPIC',str(path),'-o',str(dest)],check=True)
            dest.replace(dll)
    api=ctypes.CDLL(str(dll))
    api.prepare.argtypes=[I4,INT,I4,INT,I4,U1,I4,U1,INT,INT];api.prepare.restype=PTR
    api.close_index.argtypes=[PTR];api.close_index.restype=None
    api.query.argtypes=[PTR,INT,I4,I4,I4,I4,I4,I4,I4,F4,I8];api.query.restype=INT
    return api,sha


def path(part):
    return WORK/f'train-{int(part):03d}.parquet'


def key_digest(part):
    f,off,item=(arr('train',part,key) for key in ('feed','offset','iid'))
    return hashlib.sha256(np.column_stack((np.repeat(f,np.diff(off)),item)).astype('<i4').tobytes()).hexdigest()


def read_part(part,check_hash=True):
    """Return eight exact row-major float32 fields for every native candidate of this train shard."""
    src=path(part);card=json.loads(src.with_suffix('.json').read_text());sizes=arr('train',part,'size')
    if card['fields']!=list(FIELDS) or key_digest(part)!=card['native_key_sha256']:
        raise ValueError('Train candidates differ from compact scored file')
    frame=pl.read_parquet(src,columns=list(STORED));values=np.empty((len(frame),len(FIELDS)),'f4')
    values[:,0]=frame[FIELDS[0]].to_numpy()
    for j,name in enumerate(FIELDS[3:],3):values[:,j]=frame[name].to_numpy()
    nohist=np.frombuffer(base64.b64decode(card['packed_nonempty_history']),dtype='u1')
    valid=np.unpackbits(nohist,count=len(sizes),bitorder='little')
    values[:,1]=np.minimum(values[:,3],3000)*np.repeat(valid,sizes)
    norm=(values[:,0].astype('f8')/np.sqrt(values[:,1].astype('f8')+1)).astype('f4')
    values[:,2]=(norm.view('i4')+frame['norm_ulp'].to_numpy()).view('f4')
    if check_hash and hashlib.sha256(values.tobytes()).hexdigest()!=card['float32_sha256']:
        raise ValueError('The compact file did not reproduce the eight native columns')
    return values


def write(part,values,nonempty,source_sha,kernel_sha,elapsed,audit):
    size=arr('train',part,'size');ts=arr('train',part,'timestamp');d=day(ts);n=len(size)
    assert len(values)==int(size.sum()) and not (values<0).any() and np.isfinite(values).all()
    if not np.array_equal(values[:,1],np.minimum(values[:,3],3000)*np.repeat(nonempty,size)):
        raise ValueError('Sequence frequency and unrestricted action counts disagree')
    if np.any(values[:,4:].sum(axis=1)>values[:,3]) or np.any(values[:,3:]!=values[:,3:].astype('u4')):
        raise ValueError('Invalid action counts')
    reconstruct=(values[:,0].astype('f8')/np.sqrt(values[:,1].astype('f8')+1)).astype('f4')
    delta=values[:,2].copy().view('i4')-reconstruct.view('i4')
    if np.abs(delta).max()>1:raise ValueError('Unexpected rounding in normalized sequential feature')
    cols={FIELDS[0]:values[:,0],'norm_ulp':delta.astype('i1')}
    for c in range(3,8):
        col=values[:,c];cols[FIELDS[c]]=col.astype('u2' if col.max(initial=0)<65536 else 'u4')
    df=pl.DataFrame(cols); dest=path(part);disk_guard(df.estimated_size())
    byday={}
    rowday=np.repeat(d,size)
    for date in np.unique(d):
        use=rowday==date;byday[str(int(date))]=dict(feeds=int((d==date).sum()),rows=int(use.sum()),
            sequential=int(np.count_nonzero(values[use,0])),total_seen=int(np.count_nonzero(values[use,3])))
    with tempfile.NamedTemporaryFile(dir=WORK,suffix='.parquet',delete=False) as tmp:p=Path(tmp.name)
    df.write_parquet(p,compression='zstd',compression_level=6,statistics=False);p.replace(dest)
    card=dict(part=part,feeds=n,rows=len(values),fields=FIELDS,native_key_sha256=key_digest(part),
              float32_sha256=hashlib.sha256(values.tobytes()).hexdigest(),compact_bytes=dest.stat().st_size,
              packed_nonempty_history=base64.b64encode(np.packbits(nonempty,bitorder='little')).decode(),
              source_sha=source_sha,kernel_sha=kernel_sha,seconds=elapsed,by_day=byday,
              rows_nonzero_by_field=np.count_nonzero(values,axis=0).tolist(),removed_own_occurrences=int(audit[0]),
              eligible_occurrences_from_earlier_snapshots=int(audit[1]),rows_using_earlier_snapshots=int(audit[2]),
              sequence_rows_over_cap=int(audit[3]),nonzero_norm_ulp=int(np.count_nonzero(delta)))
    atomic_json(dest.with_suffix('.json'),card)
    if not np.array_equal(read_part(part).view('u4'),values.view('u4')):raise ValueError('Archive round-trip mismatch')
    return card


def stage(parts,name):
    WORK.mkdir(exist_ok=True,parents=True);state=create();api,sha=bind();paths=inventory('train')
    parts=sorted(set(map(int,parts)))
    if not parts or any(k not in paths for k in parts):raise ValueError('Unknown or empty native train shard set')
    with (WORK/'score.lock').open('a') as locked:
        fcntl.flock(locked,fcntl.LOCK_EX)
        now=time.monotonic()
        terms=np.unique(np.concatenate([arr('train',p,'iid') for p in parts]))
        d=np.concatenate([day(arr('train',p,'timestamp')) for p in parts])
        meta=np.memmap(META,dtype='i4',mode='r').reshape(-1,8)
        banks=[np.memmap(x,dtype=t,mode='r') for x,t in ((latest.ITEMS,'i4'),(TYPES,'u1'),(OLD_ITEMS,'i4'),(OLD_TYPES,'u1'))]
        if len(meta)>=(1<<24) or terms.min()<=0:raise ValueError('Packed range exceeded')
        idx=api.prepare(terms,len(terms),meta,len(meta),*banks,int(d.min()),int(d.max()))
        prep=time.monotonic()-now
        print('index',len(terms),'distinct requested items',round(prep,2),'seconds',flush=True);cards={}
        try:
            for p in parts:
                warm=time.monotonic();u,t,off,i=(arr('train',p,c) for c in ('uid','timestamp','offset','iid'))
                hf,h=reader(paths,'train',p)
                result=np.empty((len(i),len(FIELDS)),'f4');audit=np.zeros(4,'i8')
                if api.query(idx,len(u),u,day(t),t,off,i,hf,h,result,audit):raise ValueError('Temporal graph lookup failed')
                has=np.array([np.any(h[a:b]>0) for a,b in zip(hf[:-1],hf[1:])])
                cards[str(p)]=write(p,result,has,state['sorted_shards_sha'],sha,time.monotonic()-warm,audit)
                print('shard',p,len(u),len(i),round(time.monotonic()-warm,2),flush=True)
        finally:api.close_index(idx)
        report=dict(parts=parts,source_parts=512,source_roster=state['roster'],prior_snapshots=state['prior_snapshots'],
                    prior_events=state['prior_events'],supplement_bytes=state['source_bytes'],source_seconds=state['seconds'],
                    fields=FIELDS,native_kernel_sha=sha,source_sha=state['sorted_shards_sha'],seconds=time.monotonic()-now,
                    index_seconds=prep,process_peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,shards=cards)
        atomic_json(HERE/name,report);return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--parts',type=int,nargs='+',default=PILOT)
    parser.add_argument('--report',default='pilot.json');args=parser.parse_args()
    if Path(args.report).name!=args.report or not args.report.endswith('.json'):parser.error('Report must be a JSON filename')
    stage(args.parts,args.report)
