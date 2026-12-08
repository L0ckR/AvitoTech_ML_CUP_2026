"""Numerical positional utilities and exact rank-surface calculations."""
import ctypes
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.optimize import nnls

from ..policy.method import WORK as SOURCE, segment_indices

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-rank-slot')
WORK.mkdir(exist_ok=True)
SEEDS=(42,666)
MODES=('order','pair_fixed','pair_raw')
STEPS=np.array([0.,1/32,-1/32,1/8,-1/8,1/4,-1/4])
GRID=(0.,1/8,1/4,1/2,1.)
SIGMA=json.loads((HERE.parent/'policy/data.json').read_text())['score_rms']
TAU=SIGMA/2


def save(name,obj):
    tmp=HERE/(name+'.partial');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n');os.replace(tmp,HERE/name)


def pointers(*values):
    return [v.ctypes.data for v in values]


def library():
    src=HERE/'kernel.cpp';lib=WORK/'kernel.so'
    if not lib.exists() or lib.stat().st_mtime<src.stat().st_mtime:
        tmp=lib.with_suffix(f'.{os.getpid()}.tmp');subprocess.run(['g++','-O3','-march=native','-fopenmp','-std=c++17','-shared','-fPIC',str(src),'-o',str(tmp)],check=True);os.replace(tmp,lib)
    dll=ctypes.CDLL(str(lib));integer=ctypes.c_int;real=ctypes.c_double;p=ctypes.c_void_p
    dll.utility.argtypes= [integer,integer,real,real]+[p]*6
    dll.surface.argtypes= [integer,integer,integer]+[p]*12
    dll.proposals.argtypes=[integer]+[p]*6+[real]+[p]*3
    for fn in (dll.utility,dll.surface,dll.proposals):fn.restype=None
    return dll


def expansion(n):
    k=np.arange(n)
    theta=np.r_[0.,np.geomspace(.0001,24,160)]
    design=np.exp(-k[:,None]*theta[None,:])
    d=1./np.log2(2.+k)
    coeff=nnls(design,d,maxiter=50000)[0]
    use=coeff>1e-10
    error=np.max(np.abs(design[:,use]@coeff[use]-d))
    assert error<2e-8,error
    return np.exp(-theta[use]),coeff[use],float(error)


def setup(d,groups,step=.32):
    rows,off=segment_indices(d['off'],groups)
    b=d['b'][rows].astype('f8');y=np.ascontiguousarray(d['y'][rows],'i1')
    f=d['f'][rows];i=d['i'][rows];size=np.diff(off)
    order=np.lexsort((i,y,-b,f));grid=b[order]
    rank=np.empty(len(b),'i4');rank[order]=np.arange(len(b))-np.repeat(off[:-1],size)
    positive=(np.flatnonzero(y)-np.repeat(off[:-1],size)[y>0]).astype('i4')
    npos=np.add.reduceat(y.astype('i4'),off[:-1]);pptr=np.r_[0,npos.cumsum()].astype('i4')
    dic=np.r_[0.,np.cumsum(1/np.log2(2.+np.arange(size.max())))]
    idcg=dic[npos]
    x,a,error=expansion(max(320,int(size.max())))
    h=np.zeros(len(b),'f8');pair=np.zeros_like(b)
    lib=library()
    lib.utility(len(groups),len(a),TAU,step,*pointers(off,grid,x,a,h,pair))
    same=f[1:]==f[:-1]
    assert np.max(np.diff(h)[same])<2e-8
    assert h.min()>0 and h.max()<=1.+1e-7
    return dict(rows=rows,off=off,b=b,y=y,grid=grid,rank=rank,pptr=pptr,positive=positive,
        idcg=idcg,h=h,pair=pair,f=f,i=i,special_error=error)


def objective(basis,score,direction,steps,mode):
    off=basis['off'];s=np.ascontiguousarray(score,'f8');v=np.ascontiguousarray(direction,'f4')
    step=np.ascontiguousarray(steps,'f8');out=np.zeros((len(off)-1,len(step)),'f8')
    library().surface(len(off)-1,len(step),mode,*pointers(off,basis['pptr'],basis['positive'],basis['y'],s,v,step,
        basis['h'],basis['grid'],basis['pair'],basis['idcg'],out))
    return out
