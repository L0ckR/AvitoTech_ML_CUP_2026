"""Index first time each train buyer and exact listing appeared together, without labels."""
import argparse
import json
import os
import uuid
from pathlib import Path
import shutil
import time

import numpy as np
import polars as pl

from ...sequential_transducer.data import ROOT, parts
from ...sequential_transducer.stage import inventory

HERE = Path(__file__).parent
WORK = Path('/tmp/avito-retrieved-history-ranker/population')
BUCKET = 1 << 20
WIDTH = 21600
ORIGIN = (1788642048 // WIDTH) * WIDTH
UID_BITS = 22
PERIOD_BITS = 6
PACK_BITS = UID_BITS + PERIOD_BITS
ROLE = ('history', 'shown')
RESERVE = 10*2**30


def ensure_space(extra):
    free = shutil.disk_usage(WORK).free
    if free < RESERVE + extra + 64*2**20:
        raise OSError(f'Reserved 10 GiB for the training process, free={free}, next write={extra}')


def atomic_json(file, value):
    tmp = file.with_name(f'.{file.stem}.{uuid.uuid4().hex}.partial.json')
    tmp.write_text(json.dumps(value, indent=2)+'\n')
    os.replace(tmp, file)


def arr(split, part, name):
    return np.load(ROOT/split/f'{part:03d}'/(name+'.npy'),mmap_mode='r')


def save_keys(file, ids, user_time, lens, watermark):
    rep = np.repeat(user_time,lens)
    if len(ids) != len(rep):
        raise ValueError('Unaligned raw history')
    valid = (ids > 0) & (rep != 0)
    v = (ids[valid].astype('u8') << PACK_BITS) | rep[valid]
    v.sort()
    if len(v):
        pair = v >> PERIOD_BITS
        v = v[np.r_[True,pair[1:] != pair[:-1]]]
    ensure_space(v.nbytes)
    tmp = file.with_suffix('.tmp'); v.tofile(tmp); os.replace(tmp,file)
    return dict(entries=len(v),max_id=int(v[-1] >> np.uint64(PACK_BITS)) if len(v) else 0,
                latest_current_source_time=int(watermark))


def stage():
    folder = WORK/'runs'; folder.mkdir(parents=True,exist_ok=True)
    paths = inventory('train')
    excluded = np.unique(np.concatenate([arr(s,p,'uid') for s in ('val','test') for p in parts(s)]))
    excluded = excluded[excluded>0]
    np.testing.assert_array_equal(excluded,np.load('/tmp/avito-production-budget-audit/excluded.npy'))
    meta = []
    for part, path in sorted(paths.items()):
        card = folder/f'{part:03d}.json'
        if card.exists():
            meta.append(json.loads(card.read_text()));continue
        user, clock, feed = [arr('train',part,n) for n in ('uid','timestamp','feed')]
        b = ((clock.astype('i8')-ORIGIN)//WIDTH).astype('i4')
        assert b.min()>=0 and b.max()<2**PERIOD_BITS and user.max()<2**UID_BITS
        allowed = (user>0) & ~np.isin(user,excluded)
        packed = (user.astype('u8')<<PERIOD_BITS) | b.astype('u8');packed[~allowed]=0
        f = pl.read_parquet(path,columns=['feed_id','history__item_id'])
        np.testing.assert_array_equal(f['feed_id'].to_numpy(), feed)
        hist = f['history__item_id']; hlen = hist.list.len().fill_null(0).to_numpy()
        hid = hist.filter(pl.Series(hlen>0)).explode().to_numpy(); assert hid.dtype == np.int32
        record = dict(part=part, eligible_feeds=int(allowed.sum()))
        for role,ids,lens in [('history',hid,hlen),('shown',arr('train',part,'iid'),arr('train',part,'size'))]:
            record[role]=save_keys(folder/f'{part:03d}-{role}.bin',ids,packed,lens,clock[allowed].max())
        atomic_json(card,record);meta.append(record)
        if part%16==15: print('stage',part+1,flush=True)
    atomic_json(WORK/'runs.json',dict(shards=meta,excluded_eval_buyers=len(excluded),width=WIDTH,origin=ORIGIN))


def merge(role):
    out = WORK/f'{role}.json'
    if out.exists(): return
    rows=json.loads((WORK/'runs.json').read_text())['shards']
    maxid=max(m[role]['max_id'] for m in rows)
    paths=[WORK/'runs'/f'{m["part"]:03d}-{role}.bin' for m in rows]
    mm=[np.memmap(p,mode='r',dtype='u8') for p in paths]
    boundaries=np.arange(0,maxid+BUCKET*2,BUCKET,dtype='u8')
    offsets=np.stack([np.searchsorted(a,boundaries<<PACK_BITS) for a in mm]);limit=(maxid//BUCKET)+1
    registered=0
    ptr_path = WORK/f'{role}-ptr.partial'; post_path=WORK/f'{role}-post.partial'
    with ptr_path.open('wb') as fc,post_path.open('wb') as fp:
        for q in range(limit):
            part=np.concatenate([a[left:right] for a,(left,right) in zip(mm,offsets[:,q:q+2])]);part.sort()
            pair=part>>PERIOD_BITS
            v=part[np.r_[True,pair[1:]!=pair[:-1]]] if len(part) else part
            del part,pair
            iid=(v>>PACK_BITS).astype('i4'); lo=int(boundaries[q]); hi=min(lo+BUCKET,maxid+1)
            counts=np.bincount(iid-lo,minlength=hi-lo)
            regs=np.empty(len(counts),dtype='u4'); regs[0]=registered
            if len(regs)>1: np.cumsum(counts[:-1],dtype='u4',out=regs[1:]);regs[1:]+=registered
            # Group buyers of each item by first observation interval and then by UID.
            encoded=(v & np.uint64((1<<PERIOD_BITS)-1))<<UID_BITS
            encoded|=(v>>PERIOD_BITS) & np.uint64((1<<UID_BITS)-1)
            encoded|=iid.astype('u8')<<PACK_BITS
            encoded.sort(); posts=(encoded & np.uint64((1<<PACK_BITS)-1)).astype('u4')
            ensure_space(regs.nbytes+posts.nbytes)
            regs.tofile(fc);posts.tofile(fp);registered+=len(posts)
            if q%16==15: print('merge',role,q+1,'/',limit,registered,flush=True)
        np.asarray([registered],dtype='u4').tofile(fc)
    assert registered<2**32
    os.replace(ptr_path,WORK/f'{role}-ptr.bin');os.replace(post_path,WORK/f'{role}-post.bin')
    atomic_json(out,dict(role=role,maxid=maxid,distinct_buyer_item=registered,shards=len(rows),width=WIDTH,origin=ORIGIN))
    for file in paths: file.unlink()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['stage','merge','all']);args=parser.parse_args()
    WORK.mkdir(parents=True,exist_ok=True)
    if args.phase in ('stage','all') and not (WORK/'runs.json').exists(): stage()
    if args.phase in ('merge','all'):
        for role in ROLE: merge(role)


if __name__ == '__main__': main()
