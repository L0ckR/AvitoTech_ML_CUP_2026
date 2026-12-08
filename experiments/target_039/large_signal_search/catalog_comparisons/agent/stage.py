"""Connected substitutes on raw, uncompressed official 128-byte item vectors."""
import ctypes
import subprocess
from pathlib import Path
import numpy as np

from ...sequential_transducer.data import ROOT,vectors

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-catalog-comparisons-agent')
NAMES=['cos85','cos90','cos95','cos97','cos985','cos995','identical','cos95_equal_f2','cos95_equal_f1_f2_f3','cos95_equal_f1_to_f5']

def ar(p,k):return np.load(p/(k+'.npy'),mmap_mode='r')
def library():
    so=WORK/'groups.so';subprocess.run(['g++','-std=c++17','-O3','-fopenmp','-march=native','-fPIC','-shared',str(HERE/'groups.cpp'),'-o',str(so)],check=True)
    fn=ctypes.CDLL(str(so)).groups;fn.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*7;fn.restype=None
    return fn

def main():
    WORK.mkdir(exist_ok=True)
    keys=[];raws=[];cats=[];fields=[];rows=[]
    for p in sorted((ROOT/'val').glob('[0-9][0-9][0-9]')):
        keys.append(np.repeat(ar(p,'feed'),ar(p,'size')))
        raws.append(ar(p,'iid'));cats.append(ar(p,'cat'));fields.append(ar(p,'x'));rows.append(ar(p,'idx'))
    f=np.concatenate(keys);i=np.concatenate(raws);order=np.lexsort((i,f))
    f=f[order];i=i[order];c=np.concatenate(cats)[order];x=np.concatenate(fields)[order];idx=np.concatenate(rows)[order]
    vec=np.zeros((len(f),128),'i1')
    source=vectors('val')
    ok=idx>=0;vec[ok]=source[idx[ok]]
    n=len(NAMES);st=np.flatnonzero(np.r_[True,np.diff(f)!=0]);off=np.r_[st,len(f)].astype('i4')
    groups=np.empty((len(i),n),'i4');counts=np.zeros((len(st),n),'i8')
    args=(off,c,i,vec,x,groups,counts)
    assert x.dtype==np.float32 and x.shape==(len(f),5)
    fn=library();fn(len(st),*[ctypes.c_void_p(a.ctypes.data) for a in args])
    assert np.all(f[groups]==f[:,None]) and np.all(c[groups]==c[:,None])
    np.savez(WORK/'groups.npz',f=f,i=i,groups=groups,edges=counts,offset=off,cat=c,x=x,idx=idx)
    print('all edges',dict(zip(NAMES,counts.sum(0))),flush=True)
if __name__=='__main__':main()
