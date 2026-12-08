"""Bit-preserving CPU preparation for repeated training shards or 512-feed normalization."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import os
import shutil
import tempfile

import numpy as np
import torch

from .compare import native
from ..history import _LocalVectorsShard
from ...sequential_transducer.batches import GPUBlock


def local_indices(shard):
    original=np.concatenate((shard.idx,shard.hidx.ravel()))
    keys,inverse=np.unique(original,return_inverse=True)
    missing=int(keys[0]==-1)
    if keys[0]<-1:raise ValueError('Unknown missing vector code')
    keys=keys[missing:]
    if not len(keys):keys=np.asarray([0],np.int32)
    inverse=inverse.astype(np.int32).ravel()-missing;cut=len(shard.idx)
    return _LocalVectorsShard(shard,inverse[:cut],inverse[cut:].reshape(shard.hidx.shape),keys)


def available_rows(local,selected):
    selected=np.asarray(selected)
    if selected.dtype.kind not in 'iu' or selected.ndim!=1 or not len(selected) or selected.min()<0 or selected.max()>=len(local):
        raise ValueError('Expected valid local feed indices')
    selected=np.unique(selected)
    candidate=np.concatenate([local.idx[local.offset[i]:local.offset[i+1]] for i in selected]);hist=local.hidx[selected].ravel()
    used=np.unique(np.r_[candidate,hist]);return used[used>=0]


def _gather(bank,keys,workers):
    if workers<1 or workers>4: raise ValueError('Choose between one and four CPU workers')
    dst=np.empty((len(keys),128),np.int8);fn=native()
    ranges=np.linspace(0,len(keys),workers+1,dtype=int)
    def one(span):
        a,b=span
        if a<b:fn(bank.ctypes.data,keys[a:b].ctypes.data,b-a,dst[a:b].ctypes.data,0)
    chunks=list(zip(ranges[:-1],ranges[1:]))
    if workers==1:one(chunks[0])
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:list(executor.map(one,chunks))
    return dst


def _cached(local,bank,folder,workers):
    # A file identifies the precise source bank and canonical global rows of a full shard.
    if not getattr(bank,'filename',None):
        raise ValueError('A persistent LUT cache requires the original file-backed split bank')
    path=Path(bank.filename);st=path.stat();d=hashlib.sha256()
    d.update(f'{path.resolve()}:{st.st_size}:{st.st_mtime_ns}'.encode());d.update(local.global_rows.view('u1'))
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    dest=folder/f'{local.split}-{local.part:03d}-{d.hexdigest()[:24]}.npy'
    if not dest.exists():
        if shutil.disk_usage(folder).free < 10*2**30 + len(local.global_rows)*128 + 64*2**20:
            raise OSError('Insufficient room for this optional whole-shard cache with 10 GiB reserved')
        lut=_gather(bank,local.global_rows,workers)
        with tempfile.NamedTemporaryFile(dir=folder,suffix='.partial',delete=False) as f:
            tmp=Path(f.name)
        try:
            with tmp.open('wb') as f:np.save(f,lut,allow_pickle=False)
            os.replace(tmp,dest)
        finally:tmp.unlink(missing_ok=True)
    result=np.load(dest,mmap_mode='r',allow_pickle=False)
    if result.dtype!=np.int8 or result.shape!=(len(local.global_rows),128):raise ValueError('Malformed cached LUT')
    return result


def prepare_cpu(shard, bank, *, selected=None, workers=2, cache_dir=None):
    """Prepare exactly the canonical indices, fetching only vector rows the caller may use.

    selected=None prepares all feeds. With explicit selected feed indices, all other feed
    accesses must go through the guarded device block. cache_dir is optional for a reused
    complete shard and consumes about 130 MiB per cached shard. No GPU is accessed here.
    """
    if not isinstance(bank,np.ndarray) or not bank.flags.c_contiguous or bank.dtype!=np.int8 or bank.ndim!=2 or bank.shape[1]!=128:
        raise ValueError('Expected contiguous split-specific CPU int8 [N,128] bank')
    local=local_indices(shard);keys=local.global_rows
    if keys[-1]>=len(bank): raise ValueError('Index exceeds the supplied bank')
    if selected is None:
        lut=_gather(bank,keys,workers) if cache_dir is None else _cached(local,bank,cache_dir,workers)
        return local,lut,None
    if cache_dir is not None:raise ValueError('Partial LUTs cannot enter the reusable full-shard cache')
    used=available_rows(local,selected);lut=np.zeros((len(keys),128),np.int8)
    lut[used]=_gather(bank,keys[used],workers)
    allowed=np.zeros(len(shard),bool);allowed[selected]=True
    return local,lut,allowed


class _Guard:
    def __init__(self,block,allowed):
        self.block=block;self.shard=block.shard;self.allowed=allowed;self.device=block.device
    def batch(self,ids):
        host=ids.detach().cpu().numpy() if torch.is_tensor(ids) else np.asarray(ids)
        if np.any(host<0) or np.any(host>=len(self.shard)) or not np.all(self.allowed[host]):
            raise ValueError('This LUT was materialized only for the chosen normalization feeds')
        return self.block.batch(ids)


def to_device(prepared,device):
    local,lut,allowed=prepared;block=GPUBlock(local,device)
    table=torch.from_numpy(lut.copy() if not lut.flags.writeable and torch.device(device).type=='cpu' else lut).to(device)
    return (_Guard(block,allowed) if allowed is not None else block),table


def normalization_ids(eligible,sample_size=512):
    return np.random.default_rng(9041).choice(eligible,min(sample_size,len(eligible)),replace=False)
