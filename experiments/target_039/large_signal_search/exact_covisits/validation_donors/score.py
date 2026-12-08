"""Offline scoring from complete lists of donor and query item IDs; witnesses are saved for replay."""
import ctypes
import subprocess
import numpy as np
from .stage import WORK,HERE,save

def encode(values,terms):
    ix=np.searchsorted(terms,values)
    return np.where(terms[np.minimum(ix,len(terms)-1)]==values,ix,-1).astype('i4')

def main():
    lib=WORK/'witness.so';subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(HERE/'witness.cpp'),'-o',str(lib)],check=True)
    query=ctypes.CDLL(str(lib)).search;query.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*16;query.restype=None
    bank=dict(np.load(WORK/'bank.npz'));out={};splits={k:dict(np.load(WORK/(k+'-query.npz'))) for k in ('val','test')}
    for arm in ('val','train','sham'):
        data=bank[arm];ptr=bank[arm+'_ptr'];doc=np.repeat(np.arange(len(ptr)-1,dtype='i4'),np.diff(ptr))
        terms=np.unique(data)
        packed=(np.searchsorted(terms,data).astype('i8')<<32)+doc
        kp=np.unique(packed);posting=(kp&0xffffffff).astype('i4')
        indptr=np.r_[0,np.bincount((kp>>32).astype('i4'),minlength=len(terms)).cumsum(dtype='i8')]
        out[arm]={'unique_donor_pairs':len(posting)}
        for split,dd in splits.items():
            h=encode(dd['hist'],terms);item=encode(dd['items'],terms);outcome=np.full((len(item),2),-1,'i4')
            actual=bank['train_u'] if arm=='train' else bank['u']
            args=[dd['ip'],dd['hp'],item,h,indptr,posting,dd['u'],dd['t'],dd['block'],bank['u'],actual,bank['ts'],bank['valid_through'],bank['fixed'],bank['block'],outcome]
            assert all(a.flags.c_contiguous for a in args)
            query(len(dd['u']),len(ptr)-1,*[x.ctypes.data for x in args])
            np.save(WORK/(split+'-'+arm+'.npy'),outcome)
            if split=='test':np.testing.assert_array_equal(outcome[:,0],outcome[:,1])
            out[arm][split]={'fixed_rows':int((outcome[:,0]>=0).sum()),'rolling_rows':int((outcome[:,1]>=0).sum())}
            print(arm,split,out[arm][split],flush=True)
    save('scores',out)
if __name__=='__main__':main()
