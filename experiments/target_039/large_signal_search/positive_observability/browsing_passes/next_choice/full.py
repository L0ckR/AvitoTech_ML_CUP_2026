"""Sensitivity to the number of undecided anchors: sum over every possible first item."""
import ctypes
import subprocess
import numpy as np
from .data import ARCHIVE,WORK,HERE,Shard,parts,vectors,candidate,save
from .infer import KEYS,NC,replacements


def main():
    lib=WORK/'full.so';subprocess.run(['g++','-O3','-march=native','-shared','-fPIC','-std=c++17',str(HERE/'full.cpp'),'-o',str(lib)],check=True)
    run=ctypes.CDLL(str(lib)).integrate
    run.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*12;run.restype=None
    v=np.load(ARCHIVE);i,b,f,off=(v[k] for k in ('i','b','f','off'));ff=f[off[:-1]]
    model=np.load(WORK/'model.npz');params=[np.ascontiguousarray(np.stack([model[a+'_'+k][NC:] for a in ('real','sham')])) for k in ('center','scale','coef')]
    bank=vectors('val');out=np.zeros((3,len(f)),'f4');checked=[]
    pilot=np.load(WORK/'val.npz')
    last=np.array([pilot['unknown_'+k] for k in KEYS]);seen=np.zeros(len(ff),bool)
    sample=set(np.random.default_rng(69514).choice(len(ff),48,replace=False))
    for part in parts('val'):
        sh=Shard('val',part)
        for g,feed in enumerate(sh.feed):
            j=np.searchsorted(ff,feed);rr=np.arange(off[j],off[j+1]);ids=i[rr];base=b[rr].astype('f8');n=len(rr);seen[j]=True
            if n<2:continue
            ss=np.argsort(sh.iid[sh.offset[g]:sh.offset[g+1]],kind='stable')
            np.testing.assert_array_equal(sh.iid[sh.offset[g]+ss],ids)
            c=candidate(sh,g,ss,bank);p=np.exp(base-base.max());p/=p.sum()
            all_=np.arange(n,dtype='i4');sub=replacements(all_,c['cat'],base,ids)
            args=[np.ascontiguousarray(x,dtype=t) for x,t in ((c['u']@c['u'].T,'f4'),(c['cat'],'i4'),(c['pct'],'f4'),(c['user'],'f4'),(c['share'],'f4'),(p,'f8'),(sub,'i4'))]
            def infer(ix):
                prob=np.zeros((3,n),'f8')
                run(n,len(ix),*[x.ctypes.data for x in [ix,*args,*params,prob]])
                return prob
            out[:,rr]=infer(all_)
            if j in sample:
                top=np.lexsort((ids,-base))[:16].astype('i4')
                checked.append(float(abs(infer(top)-last[:,rr]).max()))
    assert seen.all() and np.isfinite(out).all() and max(checked)<1e-4
    np.savez(WORK/'all-val.npz',**{'unknown_'+k:out[j] for j,k in enumerate(KEYS)},
            valid=pilot['valid'],seed=pilot['seed'],mass=np.ones(len(seen),'f4'))
    save('full-audit',dict(menus=len(ff),rows=len(f),dense_top16_checks=len(checked),maximum_top16_difference=max(checked)))

if __name__=='__main__':main()
