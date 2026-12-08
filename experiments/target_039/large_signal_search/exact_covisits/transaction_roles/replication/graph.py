"""Enumerate old graph risks and exact outcomes in the two disjoint later banks."""
import argparse
import ctypes
import hashlib
import subprocess

import numpy as np
from .stage import a,WORK,HERE,OUT,FRESH


def run(split):
    directory=OUT[split]
    recent=FRESH/split
    kernel=HERE/"kernel.cpp"
    lib=WORK/("kernel-"+hashlib.sha256(kernel.read_bytes()).hexdigest()[:12]+".so")
    if not lib.exists():
        subprocess.run(["g++","-O3","-std=c++17","-fPIC","-shared",str(kernel),"-o",str(lib)],check=True)
    c=ctypes.CDLL(str(lib))
    ip=a(directory,"query_off")
    allrows=len(a(directory,"query_item"))
    q=len(ip)-1
    cols=["hist_off","history","query_off","query_item","indptr","docs"]
    def address(values):
        assert all(x.flags.c_contiguous for x in values)
        return [ctypes.c_void_p(v.ctypes.data) for v in values]
    src=[a(directory,x) for x in cols]
    dst=[a(recent,x) for x in cols]
    for j in range(4):
        np.testing.assert_array_equal(src[j],dst[j])
    for arr in (src,dst):
        assert [v.dtype for v in arr]==[np.int64,np.int32,np.int64,np.int32,np.int64,np.int32]
    active,cell,sham,depth=[a(WORK,k) for k in ("old_active","cell","sham","depth")]
    x=np.zeros((allrows,18),"f4")
    c.forecast(q,len(active),len(src[4])-1,*address([*src,active,cell,sham,depth,x]))
    assert np.isfinite(x).all() and (x>=0).all()
    np.save(WORK/("features-"+split+".npy"),x)
    parts=a(WORK,"future")
    future=np.zeros((allrows,2),"u1")
    c.future_labels(q,len(parts),*address([*dst,parts,future]))
    np.save(WORK/("future-"+split+".npy"),future)
    print("ROWS",len(x),"witnesses",(x[:,6]>0).sum(),future.sum(0).tolist(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=("val","test"))
    run(p.parse_args().split)
