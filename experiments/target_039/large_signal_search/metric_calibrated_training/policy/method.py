"""Rao--Blackwellized full-slate PL reward and unbiased coordinate gradient."""
import ctypes
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.special import logsumexp

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-metric-policy')
SEEDS=(42,666)
FACTORS=(.5,1.)
DRAWS=12
BATCH=64
EPOCHS=5
GRID=(0.,.125,.25,.5,1.)


def save(name,obj):
    tmp=HERE/(name+'.partial');tmp.write_text(json.dumps(obj,indent=2)+'\n');os.replace(tmp,HERE/name)


def getlib():
    src=HERE/'kernel.cpp';lib=WORK/'kernel.so';WORK.mkdir(exist_ok=True)
    if not lib.exists() or lib.stat().st_mtime<src.stat().st_mtime:
        tmp=WORK/('kernel-'+str(os.getpid())+'.so');subprocess.run(['g++','-O3','-march=native','-std=c++17','-fopenmp','-shared','-fPIC',str(src),'-o',str(tmp)],check=True);os.replace(tmp,lib)
    dll=ctypes.CDLL(str(lib));dll.policy.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_uint64]+[ctypes.c_void_p]*6
    dll.policy.restype=None;return dll


def policy(lib,s,y,off,keys,tau,seed,draws):
    assert draws>0 and tau>0
    s=np.ascontiguousarray(s,dtype='f8');y=np.ascontiguousarray(y,'i1');off=np.ascontiguousarray(off,'i4')
    keys=np.ascontiguousarray(keys,'i4');r=np.zeros(len(keys),'f8');g=np.zeros(len(s),'f8')
    assert len(off)==len(keys)+1 and off[0]==0 and off[-1]==len(s) and y.shape==s.shape
    lib.policy(len(keys),draws,tau,seed,*[z.ctypes.data for z in (off,keys,s,y,r,g)])
    assert np.isfinite(r).all() and np.isfinite(g).all()
    return r,g


def listnet(s,y,off,tau):
    n=np.diff(off);st=off[:-1];z=(s-np.repeat(np.maximum.reduceat(s,st),n))/tau
    odds=np.exp(z);den=np.add.reduceat(odds,st);total=np.add.reduceat(y,st)
    p=odds/np.repeat(den,n);target=y/np.repeat(total.clip(1),n)
    loss=np.log(den)-np.add.reduceat(target*z,st)
    grad=(p-target)/tau
    valid=np.repeat(total>0,n)
    return np.where(total,loss,0.),np.where(valid,grad,0.)


def segment_indices(offset,groups):
    sizes=np.diff(offset)[groups]
    loc=np.r_[0,sizes.cumsum()].astype('i4')
    ids=np.arange(loc[-1],dtype='i4')+np.repeat(offset[groups]-loc[:-1],sizes)
    return ids,loc
