"""Compare cache-aware exact 128-byte gathers on a bounded sample of a real shard."""
import ctypes
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import uuid

import numpy as np
from .profile import HERE,residency,measure
from ..history import load_shard
from ...sequential_transducer.data import vectors


@lru_cache(maxsize=1)
def native():
    src=HERE/'gather.cpp';sha=hashlib.sha256(src.read_bytes()).hexdigest()[:12];out=Path('/tmp/avito-retrieved-history-ranker')/f'fast-gather-{sha}.so'
    if not out.exists():
        tmp=out.with_name(f'.{out.name}.{uuid.uuid4().hex}.tmp')
        subprocess.run(['c++','-std=c++17','-O3','-march=native','-shared','-fPIC',str(src),'-o',str(tmp)],check=True);os.replace(tmp,out)
    k=ctypes.CDLL(str(out)).gather_rows;k.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int64,ctypes.c_void_p,ctypes.c_int];k.restype=None
    return k


def gather(bank,keys,ahead):
    out=np.empty((len(keys),128),dtype=np.int8);native()(bank.ctypes.data,keys.ctypes.data,len(keys),out.ctypes.data,ahead);return out


def main():
    s=load_shard('train',0);bank=vectors('train');keys=np.unique(np.concatenate((s.idx,s.hidx.ravel())));keys=keys[keys>=0]
    # Eight disjoint file intervals spanning the actual local LUT, together 1/32 of its rows.
    sample=np.concatenate([keys[i:i+4096] for i in np.linspace(0,len(keys)-4096,8,dtype=int)])
    rec=dict(sample=len(sample),spans=8,warm_fraction=residency(bank),phases={});t=rec['phases'];native()
    ref=measure('numpy_first',lambda:bank[sample],t)
    for name,fn in [('numpy_repeat',lambda:bank[sample]),('numpy_take',lambda:np.take(bank,sample,axis=0)),
                    ('numpy_void',lambda:bank.view('V128').ravel()[sample].view('i1').reshape(-1,128)),
                    ('native_memcpy',lambda:gather(bank,sample,0)),('native_prefetch32',lambda:gather(bank,sample,32)),
                    ('numpy_last',lambda:bank[sample])]:
        vals=measure(name,fn,t);np.testing.assert_array_equal(ref,vals)
    (HERE/'gather-comparison.json').write_text(json.dumps(rec,indent=2)+'\n')

if __name__=='__main__':main()
