"""Personal event-conditioned catalog-signature likelihood and unobserved-ID return links."""
import ctypes
import subprocess
import numpy as np
from ...sequential_transducer.data import vectors
from ...catalog_comparisons.agent.stage import WORK as CAND
from .raw import WORK,HERE,save

def main():
    vec=vectors('val');p=np.load(CAND/'groups.npz');h=np.load(WORK/'history.npz');s=np.load(WORK/'signatures.npz')
    off=p['offset'].astype('i4');feeds=p['f'][off[:-1]];np.testing.assert_array_equal(h['f'],feeds)
    meta=np.zeros((len(feeds),4),'i4');score=np.zeros((len(p['i']),18),'f4')
    args=[off,p['idx'],p['cat'],feeds,h['len'],h['id'],h['idx'],h['cat'],h['type'],h['source'],vec,s['joint'],s['amp'],score,meta]
    assert all(a.flags.c_contiguous for a in args)
    so=WORK/'features.so'
    subprocess.run(['g++','-O3','-march=native','-fpic','-shared','-std=c++17','-fopenmp',str(HERE/'features.cpp'),'-o',str(so)],check=True)
    fn=ctypes.CDLL(str(so)).score;fn.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*len(args);fn.restype=None
    fn(len(feeds),*[ctypes.c_void_p(a.ctypes.data) for a in args]);assert np.isfinite(score).all()
    np.save(WORK/'scores.npy',score);np.save(WORK/'meta.npy',meta)
    note=dict(feeds=len(feeds),rows=len(score),feeds_with_signature_derangement=int((meta[:,0]>0).sum()),confirmed_returns_to_hidden_id=int(meta[:,1].sum()),
      matched_hidden_return_links=int(meta[:,2].sum()),feeds_with_matched_hidden_return=int((meta[:,2]>0).sum()),candidate_rows_mixed_type_history=int(meta[:,3].sum()),
      rows_where_amplitude_and_placebo_differ=int((np.max(abs(score[:,2:7]-score[:,7:12]),axis=1)>1e-7).sum()),
      rows_where_bridge_and_placebo_differ=int((np.max(abs(score[:,12:15]-score[:,15:18]),axis=1)>1e-7).sum()))
    save('inventory',note);print(note)
if __name__=='__main__':main()
