"""Reuse the audited geometry kernel on every candidate and add a source-only position nuisance."""
import ctypes
import subprocess
import sys
from pathlib import Path
import numpy as np
from ...slate_state_distribution.run import HERE as KERNEL
from ...sequential_transducer.data import Shard,parts,vectors
from ..browsing_passes.next_choice.data import ARCHIVE
from .roster import WORK,write


IDX=np.r_[np.arange(13),np.arange(13,18),np.arange(26,31),np.arange(42,57)]
NC=len(IDX)+5
NP=10


def kernel():
    so=WORK/'geometry.so'
    if not so.exists():
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-fopenmp','-fPIC','-shared',str(KERNEL/'features.cpp'),'-o',str(so)],check=True)
    dll=ctypes.CDLL(str(so));assert dll.dimension()==57
    fn=dll.design;fn.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*13;fn.restype=None
    return fn


def positions(p,size):
    relative=p/np.maximum(size-1,1)
    return np.column_stack((p==0,p==1,p==2,p<5,p<10,p<20,relative,relative**2,np.log1p(p),np.log1p(p)/np.log1p(size))).astype('f4')


def run(split):
    fn=kernel();bank=vectors(split);roster=np.load(WORK/'roster.npz') if split=='train' else None
    if split=='train':
        off=np.r_[0,np.cumsum(roster['size'],dtype='i8')]
    elif split=='val':
        d=np.load(ARCHIVE);off=d['off'];keys=d['f'][off[:-1]];item=d['i']
    else:
        import polars as pl
        from ...exact_covisits.recent.release import OUT
        panel=pl.read_parquet(OUT).sort(['feed_id','item_id']);f=panel['feed_id'].to_numpy();item=panel['item_id'].to_numpy()
        off=np.r_[0,1+np.flatnonzero(f[:-1]!=f[1:]),len(f)];keys=f[off[:-1]]
    n=int(off[-1])
    out=np.lib.format.open_memmap(WORK/(split+'-features.npy'),mode='w+',dtype='f4',shape=(n,NC+NP if split=='train' else NC))
    seen=np.zeros(len(off)-1,bool)
    for part in parts(split):
        sh=Shard(split,part)
        if split=='train':
            rr=np.flatnonzero(roster['part']==part);g=roster['menu'][rr];idx=rr
            np.testing.assert_array_equal(sh.feed[g],roster['feed'][rr])
        else:
            g=np.arange(len(sh.feed));idx=np.searchsorted(keys,sh.feed);np.testing.assert_array_equal(keys[idx],sh.feed)
        assert not seen[idx].any();seen[idx]=True
        for ss in range(0,len(g),256):
            menus=g[ss:ss+256];at=idx[ss:ss+256];ns=sh.size[menus].astype('i4');ptr=np.r_[0,ns.cumsum(dtype='i8')]
            rep=np.repeat(np.arange(len(at)),ns);loc=np.arange(ptr[-1])-ptr[rep];flat=sh.offset[menus[rep]]+loc
            hidx=np.full((len(at),256),-1,'i4');hcat=np.full((len(at),256),-1,'i1')
            hidx[:,:128]=sh.hidx[menus];hcat[:,:128]=sh.hcat[menus];hn=np.ascontiguousarray(sh.hlen[menus],'i2')
            xx=sh.x[flat].copy();np.nan_to_num(xx,copy=False,nan=.5)
            wide=np.zeros((ptr[-1],57),'f4')
            args=[ptr,sh.idx[flat],sh.cat[flat],xx,hidx,hcat,hn,sh.user[menus],bank,None,None,wide,None]
            fn(0,len(at),*[None if x is None else x.ctypes.data for x in args])
            pct=sh.rank2[flat].astype('f4')/(2*ns[rep,None])
            mat=np.column_stack((wide[:,IDX],pct))
            if split=='train':
                val=np.column_stack((mat,positions(sh.pos[flat].astype('f4'),ns[rep])))
                assert np.all(np.diff(at)==1);out[off[at[0]]:off[at[-1]+1]]=val
            else:
                for j,host in enumerate(at):
                    t=slice(ptr[j],ptr[j+1]);take=np.argsort(sh.iid[flat[t]],kind='stable');r=slice(off[host],off[host+1])
                    np.testing.assert_array_equal(item[r],sh.iid[flat[t]][take]);out[r]=mat[t][take]
            assert np.isfinite(mat).all()
        if (part+1)%128==0:print(split,part+1,flush=True)
    assert seen.all();out.flush();write('features-'+split,dict(menus=int(seen.sum()),rows=n,serving_inputs=NC,source_nuisance=NP if split=='train' else 0))
if __name__=='__main__':run(sys.argv[1])
