import ctypes
import os
import subprocess
import numpy as np
from .stage import HERE,W


def lib():
    p=W/'rating.so';src=HERE/'kernel.cpp'
    if not p.exists() or p.stat().st_mtime<src.stat().st_mtime:
        t=p.with_suffix('.tmp'+str(os.getpid()));subprocess.run(['g++','-O3','-march=native','-std=c++17','-fopenmp','-shared','-fPIC',str(src),'-o',str(t)],check=True);t.replace(p)
    dll=ctypes.CDLL(str(p));i=ctypes.c_int;q=ctypes.c_void_p
    dll.swaps.argtypes=[i,q,q,q,q,ctypes.c_uint64]
    dll.probabilities.argtypes=[i,q,q,q,q]
    dll.moments.argtypes=[i]*5+[q]*6
    dll.metrics.argtypes=[i]+[q]*8
    for f in (dll.swaps,dll.probabilities,dll.moments,dll.metrics):f.restype=None
    return dll


def ptr(*v):return [a.ctypes.data for a in v]
