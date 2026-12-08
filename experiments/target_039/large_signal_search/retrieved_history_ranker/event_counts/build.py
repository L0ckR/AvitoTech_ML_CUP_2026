"""Build candidate-only counts of ten real event types from past train donors, excluding the current buyer."""
import argparse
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

from .source import HERE, WORK, TYPES, source,disk_guard,atomic_json,arr,history
from ..seq_covisits import build as seq
from ..seq_covisits.full import source as seqsrc

NAMES=tuple(f'other_buyer_history_type_{k}' for k in range(1,11))
TERM=WORK/'catalog-ids.npy'; GLOBAL=WORK/'catalog-type-counts.npy'; TABLE=WORK/'catalog.json'
I4=seq.I4;U1=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')
U4=np.ctypeslib.ndpointer(np.uint32,flags='C_CONTIGUOUS');F4=seq.F4;INT=ctypes.c_int
LONG=ctypes.c_int64


def api():
    path=HERE/'counts.cpp';sha=hashlib.sha256(path.read_bytes()).hexdigest()
    dll=WORK/f'counts-{sha[:16]}.so'
    if not dll.exists():
        with tempfile.TemporaryDirectory(dir=WORK) as folder:
            output=Path(folder)/'counts.so'
            subprocess.run(['c++','-std=c++17','-O2','-shared','-fPIC',str(path),'-o',str(output)],check=True)
            output.replace(dll)
    lib=ctypes.CDLL(str(dll))
    lib.count_events.argtypes=[INT,I4,LONG,I4,U1,U4];lib.count_events.restype=None
    lib.subtract_owner.argtypes=[INT,I4,I4,I4,I4,I4,U1,I4,I4,I4,U4,F4,seq.I8];lib.subtract_owner.restype=INT
    return lib,sha


def store(path,values):
    disk_guard(values.nbytes+128)
    with tempfile.NamedTemporaryFile(dir=WORK,delete=False) as tmp:
        np.save(tmp,values);dest=Path(tmp.name)
    dest.replace(path)


def table(lib,native_sha,typed,items,types):
    if TABLE.exists():
        info=json.loads(TABLE.read_text())
        if (info['source_typed_sha'],info['native_sha256'])!=(typed['sha256_of_shard_digests'],native_sha):
            raise ValueError('Wrong persistent count catalog')
        keys=np.load(TERM,mmap_mode='r');counts=np.load(GLOBAL,mmap_mode='r')
        if counts.shape!=(len(keys),10) or counts.dtype!=np.uint32 or len(keys)!=info['catalog_ids']:
            raise ValueError('Invalid catalog shape')
        return keys,counts,info
    all_ids=[]
    for split in ('val','test'):
        all_ids.extend(arr(split,k,'iid') for k in sorted(history.inventory(split)))
    keys=np.unique(np.concatenate(all_ids));del all_ids
    if keys[0]<=0 or not np.all(keys[1:]>keys[:-1]):raise ValueError('Invalid official candidate ids')
    counts=np.zeros((len(keys),len(NAMES)),'u4');begin=time.monotonic()
    lib.count_events(len(keys),keys,len(items),items,types,counts)
    if (counts.astype('u8').sum(axis=0)>typed['type_counts']).any():raise ValueError('Global event totals mismatch')
    store(TERM,keys);store(GLOBAL,counts)
    info=dict(catalog_ids=len(keys),native_sha256=native_sha,source_typed_sha=typed['sha256_of_shard_digests'],
              candidate_type_totals=counts.sum(axis=0,dtype='u8').tolist(),seconds=time.monotonic()-begin,
              keys_sha=hashlib.sha256(keys.view('u1')).hexdigest(),count_sha=hashlib.sha256(counts.view('u1')).hexdigest(),
              source_method='query ids of each split restrict only the output storage. Counts depend solely on past train events.')
    atomic_json(TABLE,info);return keys,counts,info


def score(split,lib,native_sha,catalog,typed,meta,items,types,keys,counts,term_info):
    begin=time.monotonic(); paths=history.inventory(split)
    last_source=int(meta[:,1].max());first_time=min(int(arr(split,k,'timestamp').min()) for k in paths)
    if last_source>=first_time:raise ValueError('Source contains a current/future history')
    pos=np.full(int(meta[:,0].max())+1,-1,dtype='i4');pos[meta[:,0]]=np.arange(len(meta),dtype='i4')
    fields_sha=hashlib.sha256();seq_sha=hashlib.sha256()
    audit=np.zeros(10,'i8');frequency=np.zeros(10,'i8'); totals=np.zeros(10,'i8'); rows=feeds=0
    no_anchor_supported=affected=0;raw_from_input=hashlib.sha256()
    for k,path in sorted(paths.items()):
        u,t,off,ids=(arr(split,k,c) for c in ('uid','timestamp','offset','iid'))
        ix=np.searchsorted(keys,ids).astype('i4');np.testing.assert_array_equal(keys[ix],ids)
        own=np.full(len(u),-1,dtype='i4');allowed=(u>0)&(u<len(pos));own[allowed]=pos[u[allowed]]
        result=np.empty((len(ids),10),dtype='f4')
        code=lib.subtract_owner(len(u),u,t,own,meta,items,types,off,ids,ix,counts,result,audit)
        if code:raise ValueError(f'Owner subtraction failed with code {code}')
        total=result.sum(axis=1,dtype='f8').astype('i8')
        raw=pl.read_parquet(path,columns=['feed_id','history__item_id'],parallel='none',low_memory=True)
        np.testing.assert_array_equal(raw['feed_id'].to_numpy(),arr(split,k,'feed'))
        visible=np.repeat(raw['history__item_id'].list.max().fill_null(0).to_numpy()>0,np.diff(off))
        reference=np.load(seqsrc.WORK/f'{split}-{k:03d}.npy',mmap_mode='r')
        seq_sha.update(reference.tobytes())
        # Exact independent shared-source count, accounting for the published 3,000 cap and empty-history rule.
        np.testing.assert_array_equal(reference[:,1],np.minimum(total,3000)*visible)
        no_anchor_supported+=int((~visible&(total>0)).sum())
        affected+=int(np.any(result!=counts[ix],axis=1).sum())
        frequency+=(result>0).sum(axis=0,dtype='i8');totals+=result.sum(axis=0,dtype='f8').astype('i8')
        fields_sha.update(result.tobytes());raw_from_input.update(np.column_stack((np.repeat(raw['feed_id'].to_numpy(),np.diff(off)),ids)).astype('<i4').tobytes())
        store(WORK/f'{split}-{k:03d}.npy',result)
        feeds+=len(u);rows+=len(ids)
    verify=json.loads((seqsrc.HERE/('verified.json' if split=='val' else 'verified-test.json')).read_text())
    if raw_from_input.hexdigest()!=verify['raw_keys']['native_feed_item_order_sha256'] or seq_sha.hexdigest()!=verify['feature_sha256']:
        raise ValueError('Candidate order or reference counts changed')
    if (feeds,rows)!=(verify['raw_keys']['feeds'],verify['raw_keys']['rows']):raise ValueError('Missing official candidates')
    desc=dict(donor_parts=512,fields=NAMES,query_split=split,query_parts=len(paths),query_rows=rows,query_feeds=feeds,
              latest_donor_time=last_source,earliest_query_time=first_time,query_order_sha256=raw_from_input.hexdigest(),
              feature_sha256=fields_sha.hexdigest(),native_sha256=native_sha,donor_shard_digest=catalog['sha256_of_per_shard_digests'],
              typed_source_digest=typed['sha256_of_shard_digests'],catalog_sha256=term_info['count_sha'],
              source_donors=len(meta),source_events=len(items),source_type_events=typed['type_counts'],
              removed_query_typed_occurrences=audit.tolist(),query_rows_with_owner_subtraction=affected,
              rows_with_positive_count_by_type=frequency.tolist(),summed_count_by_type=totals.tolist(),
              checked_against_sequence_pop_all_rows=rows,rows_with_support_and_empty_own_history=no_anchor_supported,
              seconds=time.monotonic()-begin,rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    atomic_json(HERE/('build.json' if split=='val' else 'build-test.json'),desc)
    print(split,rows,feeds,desc['feature_sha256'],round(desc['seconds'],2),flush=True)


def main(splits):
    typed=source();catalog=json.loads(history.CARD.read_text());lib,native_sha=api()
    with (WORK/'table-score.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        meta=np.memmap(history.META,dtype='i4',mode='r').reshape(-1,5)
        items=np.memmap(history.ITEMS,dtype='i4',mode='r');types=np.memmap(TYPES,dtype='u1',mode='r')
        if len(items)!=len(types) or len(items)!=typed['events']:raise ValueError('Source items and types misaligned')
        keys,counts,info=table(lib,native_sha,typed,items,types)
        print('catalog',len(keys),round(info['seconds'],2),flush=True)
        for split in splits:score(split,lib,native_sha,catalog,typed,meta,items,types,keys,counts,info)


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--splits',nargs='+',choices=('val','test'),default=['val','test'])
    main(cli.parse_args().splits)
