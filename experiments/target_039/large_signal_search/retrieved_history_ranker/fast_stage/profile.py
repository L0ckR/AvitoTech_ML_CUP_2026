"""Time one actual CPU staging operation; keep the global 10.44-GB bank file-backed."""
import argparse
import ctypes
import json
import mmap
import os
from pathlib import Path
import resource
import time

import numpy as np
import torch

from ..history import load_shard
from ...sequential_transducer.data import vectors
from ...sequential_transducer.batches import GPUBlock
from ..history import _LocalVectorsShard

HERE=Path(__file__).parent


def state():
    u=resource.getrusage(resource.RUSAGE_SELF); io={}
    with open('/proc/self/io') as f:
        for line in f:
            k,v=line.split(':');io[k]=int(v)
    return np.array([time.perf_counter(),u.ru_utime,u.ru_stime,u.ru_minflt,u.ru_majflt,io['read_bytes'],
                     u.ru_nvcsw,u.ru_nivcsw])


def measure(label,fn,results):
    before=state();value=fn();delta=state()-before
    results[label]=dict(zip(('wall_s','user_s','sys_s','minor_faults','major_faults','disk_read_bytes','voluntary_ctx','involuntary_ctx'),delta.tolist()))
    print(label,results[label],flush=True);return value


def residency(bank):
    n=(bank.nbytes+4095)//4096; rss=ctypes.create_string_buffer(n)
    result=ctypes.CDLL(None,use_errno=True).mincore(ctypes.c_void_p(bank.ctypes.data),ctypes.c_size_t(bank.nbytes),rss)
    if result:raise OSError(ctypes.get_errno())
    return round(rss.raw.count(b'\1')/n,6)


def main():
    p=argparse.ArgumentParser();p.add_argument('--part',type=int,default=0);args=p.parse_args()
    torch.set_num_threads(1)
    bank=vectors('train');rec=dict(shard=args.part,bank_nbytes=bank.nbytes,cache_fraction_before=residency(bank),
                                  niceness=os.getpriority(os.PRIO_PROCESS,0),phases={})
    t=rec['phases'];s=measure('load_shard',lambda:load_shard('train',args.part),t)
    orig=measure('concatenate',lambda:np.concatenate((s.idx,s.hidx.ravel())),t)
    keys,inv=measure('unique_inverse',lambda:np.unique(orig,return_inverse=True),t)
    missing=int(keys[0]==-1);keys=keys[missing:]
    inv=measure('i32_remap',lambda:inv.astype(np.int32).ravel()-missing,t)
    local=_LocalVectorsShard(s,inv[:len(s.idx)],inv[len(s.idx):].reshape(s.hidx.shape),keys)
    lut=measure('bank_keys_first',lambda:bank[keys],t)
    again=measure('bank_keys_same_mapping',lambda:bank[keys],t)
    measure('verify_repeat',lambda:np.testing.assert_array_equal(lut,again),t)
    del again
    copied=measure('cpu_copy_lut',lambda:lut.copy(),t)
    measure('gpu_block_cpu_copy',lambda:GPUBlock(local,'cpu'),t)
    np.testing.assert_array_equal(copied,lut)
    rec.update(feeds=len(s),candidates=len(s.idx),history_slots=s.hidx.size,unique_keys=len(keys),
               cache_fraction_after=residency(bank),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (HERE/f'profile-{args.part:03d}.json').write_text(json.dumps(rec,indent=2)+'\n')

if __name__=='__main__':main()
