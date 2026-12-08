"""Measure concurrent exact candidate exposure and past demand against the same anchors."""
import ctypes
import json
import os
import subprocess

import numpy as np

from .bank import HERE, WORK, query, read, save


def placebo():
    rng=np.random.default_rng(139801)
    d=np.diff(read('shown-ptr'));cat=read('category')
    keys=cat.astype('i8')*(1+int(d.max()))+d
    order=np.lexsort((rng.random(len(d)),keys)); start=np.r_[0,np.flatnonzero(np.diff(keys[order]))+1]; length=np.diff(np.r_[start,len(d)])
    perm=np.empty(len(d),'i4');dest=np.arange(len(d))+1;dest[start+length-1]=start;perm[order]=order[dest]
    assert np.array_equal(keys[perm],keys) and np.all(np.bincount(perm,minlength=len(d))==1)
    stats={'permuted_with_positive_exposure_degree':int(((perm!=np.arange(len(d)))&(d>0)).sum()),'terms_with_positive_exposure_degree':int((d>0).sum())}
    return perm,stats


def independently_replay(out, swap, qoff, qid, hoff, hid):
    rng=np.random.default_rng(717366)
    lens=np.diff(qoff); hlen=np.diff(hoff)
    choices=np.flatnonzero((lens<=45)&(hlen>7)&(hlen<=170)&(np.maximum.reduceat(out[:,10],qoff[:-1])>0))
    checked=rng.choice(choices,size=6,replace=False)
    pd,dd,pe,de=(read(k) for k in ('demand-ptr','demand-doc','shown-ptr','shown-doc'))
    def docs(p,d,c):return d[p[c]:p[c+1]]
    maxerr=0.; n_joint=0; rows=0; pairs=0
    for g in checked:
        c=qid[qoff[g]:qoff[g+1]];a=hid[hoff[g]:hoff[g+1]]
        matrices=[]
        for p,d,keys in ((pd,dd,a),(pe,de,a),(pe,de,swap[a])):
            z=np.zeros((len(c),len(a)),'i4'); hist=[set(docs(p,d,k).tolist()) for k in keys]
            for i,x in enumerate(c):
                if x<0:continue
                cs=set(docs(p,d,x).tolist());z[i]=[len(cs & h) if x!=k and x!=ar else 0 for h,k,ar in zip(hist,keys,a,strict=True)]
            matrices.append(z)
        dm,ex,sh=matrices
        z=[dm.sum(1),(dm>0).sum(1),ex.sum(1),(ex>0).sum(1),sh.sum(1),(sh>0).sum(1)]
        for e in (ex,sh):
            m=(e.sum(0)-e)/(len(c)-1)
            z+= [(dm/np.sqrt(1+e)).sum(1), (dm/np.sqrt(1+e/(1+m))).sum(1)]
        n_joint+=int(((dm>0)&(ex>0)).sum());z+=[((dm>0)&(e>0)).sum(1) for e in (ex,sh)]
        actual=out[qoff[g]:qoff[g+1]]; exact=np.log1p(np.column_stack(z));maxerr=max(maxerr,float(abs(actual-exact).max())); np.testing.assert_allclose(actual,exact,rtol=6e-7,atol=2e-7)
        rows+=len(c);pairs+=len(c)*len(a)
    return dict(whole_feeds=len(checked),rows=rows,anchor_candidate_pairs=pairs,counts_with_both_types=n_joint,max_abs_error=maxerr)


def main():
    if not (WORK/'bank.json').is_file(): raise RuntimeError('Missing complete source index')
    perm,stats=placebo();save('permutation',perm)
    lib=WORK/'query.so';src=HERE/'query.cpp';subprocess.run(['g++','-O3','-march=native','-fPIC','-shared','-fopenmp',str(src),'-o',str(lib)],check=True)
    fn=ctypes.CDLL(str(lib)).measure
    qoff,qid,hoff,hid=(query(k) for k in ('query_off','query_item','hist_off','history'))
    pd,dd,pe,de=(read(k) for k in ('demand-ptr','demand-doc','shown-ptr','shown-doc'))
    tmp=WORK/'features.partial.npy';out=np.lib.format.open_memmap(tmp,mode='w+',shape=(len(qid),12),dtype='f4');out[:]=0.
    a=np.ctypeslib.ndpointer;fn.argtypes=[ctypes.c_int]*3+[a(dtype=t,flags='C_CONTIGUOUS') for t in ('i8','i4','i8','i4','i8','i4','i8','i4','i4','f4')];fn.restype=None
    fn(len(qoff)-1,len(read('source-uid')),6,qoff,qid,hoff,hid,pd,dd,pe,de,perm,out)
    assert np.isfinite(out).all() and np.all(out[:,6]<=out[:,7]+1e-6) and np.all(out[:,7]<=out[:,0]+1e-6)
    stats['replay']=independently_replay(out,perm,qoff,qid,hoff,hid)
    stats.update(rows=len(qid),feeds=len(qoff)-1,real_demand_hit=int((out[:,0]>0).sum()),real_shown_hit=int((out[:,2]>0).sum()),
                 sham_shown_hit=int((out[:,4]>0).sum()),single_pair_in_both=int((out[:,10]>0).sum()),single_pair_in_sham=int((out[:,11]>0).sum()))
    out.flush();del out;os.replace(tmp,WORK/'features.npy');(HERE/'query.json').write_text(json.dumps(stats,indent=2)+'\n');print(stats,flush=True)

if __name__=='__main__':main()
