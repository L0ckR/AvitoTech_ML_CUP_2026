"""Time-safe distinct-buyer and exact co-visit features in native candidate order."""
import argparse
import ctypes
from functools import lru_cache
import hashlib
import json
import os
import uuid
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from .build import HERE, WORK, ORIGIN, WIDTH, ROLE, arr, ensure_space, atomic_json
from ...sequential_transducer.data import parts

NAMES = ('population_history_buyers','population_shown_buyers','population_history_to_shown',
         'population_history_rank','population_shown_rank','population_history_to_shown_rank',
         'population_covisits_degree_1_4','population_covisits_degree_5_32',
         'population_covisits_degree_33plus','population_any_covisit')
DIM = len(NAMES)


@lru_cache(maxsize=1)
def kernel():
    src=HERE/'lookup.cpp'; sha=hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    dest=WORK/f'lookup-{sha}.so'
    if not dest.exists():
        tmp=WORK/f'lookup-{sha}.{uuid.uuid4().hex}.partial.so'
        subprocess.run(['c++','-std=c++17','-O3','-shared','-fPIC',str(src),'-o',str(tmp)],check=True)
        os.replace(tmp,dest)
    fn=ctypes.CDLL(str(dest)).lookup
    i4=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS');u4=np.ctypeslib.ndpointer(np.uint32,flags='C_CONTIGUOUS')
    f4=np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS');integer=ctypes.c_int
    fn.argtypes=[integer,ctypes.c_int64,integer,i4,i4,i4,i4,i4,integer,u4,u4,integer,u4,u4,integer,f4]
    fn.restype=None
    return fn


@lru_cache(maxsize=1)
def tables():
    result=[]
    for role in ROLE:
        meta=json.loads((WORK/f'{role}.json').read_text()); assert meta['shards']==512 and meta['width']==WIDTH
        ptr,post=[np.memmap(WORK/f'{role}-{key}.bin',mode='r',dtype='u4') for key in ('ptr','post')]
        assert len(ptr)==meta['maxid']+2 and ptr[0]==0 and ptr[-1]==len(post)==meta['distinct_buyer_item']
        result.extend((ptr,post,meta['maxid']))
    return result


def compute(split, part, selected=None):
    n=arr(split,part,'size'); offset=arr(split,part,'offset'); iid=arr(split,part,'iid')
    clock=arr(split,part,'timestamp'); owner=arr(split,part,'uid')
    anchors=arr(split,part,'hid')[:,:32]
    if selected is not None:
        index=np.asarray(selected,dtype=np.int32)
        feedrow=np.concatenate([np.arange(offset[j],offset[j+1],dtype=np.int32) for j in index])
        iid=iid[feedrow];clock=clock[index];owner=owner[index];anchors=anchors[index];n=n[index]
        offset=np.r_[np.int32(0),np.cumsum(n,dtype=np.int32)]
    if split!='train': owner=np.zeros(len(owner),dtype=np.int32) # every official holder was disallowed as a donor
    out=np.empty((len(iid),DIM),dtype=np.float32)
    kernel()(len(n),ORIGIN,WIDTH,np.ascontiguousarray(clock),np.ascontiguousarray(owner),
             np.ascontiguousarray(offset),np.ascontiguousarray(iid),np.ascontiguousarray(anchors),32,*tables(),out)
    if not np.isfinite(out).all(): raise ValueError('Non-finite graph features')
    return out


def cache_path(split, part):
    return WORK/'scores'/split/f'{int(part):03d}.npy'


def stage_one(split, part):
    dest=cache_path(split,part)
    if dest.exists(): return dest
    start=perf_counter(); x=compute(split,part); n=arr(split,part,'size'); off=arr(split,part,'offset')
    stat=dict(feeds=len(n),rows=len(x),seconds=perf_counter()-start)
    masks={'hist':x[:,0]>0,'shown':x[:,1]>0,'any':x[:,9]>0,**{str(k):x[:,k]>0 for k in (6,7,8)}}
    stat['support']={key:{'rows':int(v.sum()),'feeds':int(np.logical_or.reduceat(v,off[:-1]).sum())} for key,v in masks.items()}
    dest.parent.mkdir(parents=True,exist_ok=True)
    ensure_space(x.size*2)
    tmp=dest.with_name(f'.{dest.stem}.{uuid.uuid4().hex}.partial.npy');np.save(tmp,x.astype(np.float16));os.replace(tmp,dest)
    atomic_json(dest.with_suffix('.json'),stat)
    return dest


class PopulationBlock:
    """Pre-show [B,max candidates,10] graph inputs with zero padding."""
    def __init__(self,shard,device):
        import torch
        self.shard=shard
        src=np.load(stage_one(shard.split,shard.part),mmap_mode='r')
        if src.shape!=(len(shard.iid),DIM): raise ValueError('Stale graph feature shape')
        self.values=torch.tensor(src,device=device)
        self.offset=torch.tensor(shard.offset,device=device,dtype=torch.long)
        self.slots=torch.arange(int(shard.size.max()),device=device)
        self.size=torch.tensor(shard.size,device=device)

    def batch(self,local_ids):
        import torch
        if torch.is_tensor(local_ids): ids=local_ids.detach().cpu().numpy()
        else: ids=np.asarray(local_ids)
        if ids.ndim!=1 or not len(ids) or ids.dtype.kind not in 'iu' or min(ids)<0 or max(ids)>=len(self.shard):
            raise ValueError('Expected one or more valid local feed indices')
        idx=torch.as_tensor(ids,device=self.values.device,dtype=torch.long)
        cols=self.slots[:int(self.shard.size[ids].max())]
        pad=cols[None,:]>=self.size[idx,None]
        rows=(self.offset[idx,None]+cols[None,:]).masked_fill_(pad,0)
        return self.values[rows].float().masked_fill_(pad[...,None],0.)


def main():
    p=argparse.ArgumentParser();p.add_argument('split',choices=['train','val','test']);p.add_argument('--count',type=int,default=64)
    args=p.parse_args();pool=parts(args.split)
    if args.split=='train':pool=np.random.default_rng(51762).permutation(pool)[:args.count]
    else:pool=pool[:args.count]
    for i,k in enumerate(pool):
        stage_one(args.split,int(k))
        if i%8==7:print(args.split,i+1,flush=True)


if __name__=='__main__':main()
