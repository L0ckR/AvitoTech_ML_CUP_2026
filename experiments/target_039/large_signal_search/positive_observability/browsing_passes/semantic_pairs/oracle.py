"""Exact mathematical ceilings and binary-only oracle ranking; no group labels enter the learned ranker."""
import ctypes
import subprocess
import numpy as np
from .data import HERE,WORK,ARCHIVE,save
from ....metric_calibrated_training.policy.method import segment_indices
from ....target_guided_updates.evaluate import assess,compare,official_scorer


def main():
    so=WORK/'bound.so';subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(HERE/'ceiling.cpp'),'-o',str(so)],check=True)
    run=ctypes.CDLL(str(so)).ceilings;run.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*5;run.restype=None
    z=np.load(WORK/'val.npz');d=dict(np.load(ARCHIVE));f,i,b,y,off=(d[k] for k in ('f','i','b','y','off'))
    gg,a=z['g'],z['a'];y=y.astype('u1');judge=official_scorer()
    pools={p:segment_indices(off,np.flatnonzero(d[p]))[0] for p in ('fit','cal','early','late')}
    refs={p:assess(b[r],f[r],i[r],y[r],judge) for p,r in pools.items()};out={};grid=[0.,.25,.5,1.,2.,3.,4.,8.,100.]
    for tag,other in [('real',z['b']),('sham',z['fake'])]:
        t=y[a]+y[other];good=t>0;hit=np.zeros(len(y),'u1');hit[a[good]]=hit[other[good]]=1
        ceiling=np.zeros((len(off)-1,2),'f8')
        for j,(lo,hi) in enumerate(zip(off[:-1],off[1:])):
            sl=slice(lo,hi);run(int(hi-lo),*[q.ctypes.data for q in (b[sl],i[sl],y[sl],hit[sl],ceiling[j])])
        def fixed(p,delta):
            rr=pools[p];return assess(b[rr].astype('f8')+delta*hit[rr],f[rr],i[rr],y[rr])
        search=[float((fixed('cal',v)['ndcg']-refs['cal']['ndcg']).mean()) for v in grid];dose=grid[int(np.argmax(search))]
        stats={}
        for p in pools:
            mask=d[p][gg];r=pools[p];j=d[p];tr=t[mask];rv=refs[p]['ndcg']
            lift=fixed(p,100.);selected=fixed(p,dose)
            assert np.min(ceiling[j,0]-np.maximum(rv,lift['ndcg']))>-1e-9 and np.min(ceiling[j,1]-ceiling[j,0])>-1e-9
            change=z['b']!=z['fake']
            stats[p]=dict(feeds=int(j.sum()),feeds_with_pairs=len(np.unique(gg[mask])),feeds_with_any_positive_pair=len(np.unique(gg[mask&good])),
                pairs=int(mask.sum()),candidates=int(2*mask.sum()),candidate_total=len(r),covered_positives=int(tr.sum()),all_positives=int(y[r].sum()),
                any_positive_pairs=int(np.sum(tr>0)),both_positive_pairs=int(np.sum(tr==2)),same_unchanged_pairs=int(np.sum(mask&~change)),
                eligible_changed_pairs=int(np.sum(mask&change)),exchanged_hit_pairs=int(np.sum(mask&change&good)),
                mean_cosine=float(z['cos' if tag=='real' else 'sham_cos'][mask].mean()),
                binary_lift=compare(lift,refs[p],y[r]),calibrated_binary_shift=compare(selected,refs[p],y[r]),
                per_feed_best_common_shift_delta=float(np.mean(ceiling[j,0]-rv)),
                best_protected_interleaving_delta=float(np.mean(ceiling[j,1]-rv)))
        out[tag]=dict(grid=grid,cal_deltas=search,selected=dose,stats=stats)
    save('coverage-oracle',out)

if __name__=='__main__':main()
