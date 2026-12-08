"""All priors integrate the very same precomputed geometric conditional distribution."""
import ctypes
import json
import subprocess

import numpy as np
from .priors import WORK,SOURCE,ARCHIVE,HERE,NAMES,save,priors
from ..data import Shard,parts,vectors,candidate
from ..infer import NC,KEYS,replacements

def main():
    lib=WORK/'cond.so';subprocess.run(['g++','-O3','-march=native','-std=c++17','-fPIC','-shared',str(HERE/'conditional.cpp'),'-o',str(lib)],check=True)
    cond=ctypes.CDLL(str(lib)).conditional;cond.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*11;cond.restype=None
    v=np.load(ARCHIVE);base,ids,ff,ptr=(v[k] for k in ('b','i','f','off'));keys=ff[ptr[:-1]]
    beta=json.loads((HERE/'temperatures.json').read_text());model=np.load(SOURCE/'model.npz')
    par=[np.stack([model[a+'_'+k][NC:] for a in ('real','sham')]) for k in ('center','scale','coef')]
    old=np.load(SOURCE/'all-val.npz');arch=np.stack([old['unknown_'+k] for k in KEYS])
    bank=vectors('val');nvar=len(NAMES);out=np.empty((nvar,3,len(ids)),'f4')
    seen=np.zeros(len(keys),bool);error=0.;invariant=0.;diagonal=0.
    for p in parts('val'):
        sh=Shard('val',p)
        for g,f in enumerate(sh.feed):
            j=np.searchsorted(keys,f);rr=np.arange(ptr[j],ptr[j+1]);n=len(rr);assert keys[j]==f and not seen[j];seen[j]=True
            if n==1:out[:,:,rr]=0;continue
            ii=ids[rr];b=base[rr].astype('f8');q=np.exp(b-b.max());q/=q.sum()
            order=np.argsort(sh.iid[sh.offset[g]:sh.offset[g+1]],kind='stable');np.testing.assert_array_equal(ii,sh.iid[sh.offset[g]+order])
            c=candidate(sh,g,order,bank)
            alt=replacements(np.arange(n),c['cat'],b,ii)
            args=[np.ascontiguousarray(x,dtype=t) for x,t in ((c['u']@c['u'].T,'f4'),(c['cat'],'i4'),(c['pct'],'f4'),
                  (c['user'],'f4'),(c['share'],'f4'),(q,'f8'),(alt,'i4'))]
            conditional=np.empty((4,n,n),'f8');cond(n,*[x.ctypes.data for x in [*args,*par,conditional]])
            choices,top=priors(b,ii,beta)
            # Same leave-one-out normalization with and without the conditional choice head.
            weighted=choices/(1-q)[None,:];null=weighted.sum(1,keepdims=True)-weighted
            # LOO limit when the topical prior is a point mass on the candidate itself.
            null[-1,top[0]]=1/(1-q[top[1]])
            for h,k in enumerate((0,1,3)):
                likelihood=conditional[k]
                invariant=max(invariant,float(np.max(abs(likelihood@q-1))))
                diagonal=max(diagonal,float(abs(likelihood.diagonal()).max()))
                mix=choices@likelihood
                mix[-1,top[0]]=likelihood[top[1],top[0]]
                out[:,h,rr]=np.log(mix/null)
            error=max(error,float(abs(out[0,:,rr].T-arch[:,rr]).max()))
    assert seen.all() and np.isfinite(out).all() and error<1e-5 and invariant<1e-10 and diagonal==0.
    np.save(WORK/'scores.npy',out)
    save('inference',dict(priors=NAMES,arms=KEYS,rows=len(ff),menus=len(keys),unit_vs_existing_all_max_error=error,
         conditional_normalization_max_error=invariant,conditional_diagonal_max=diagonal))

if __name__=='__main__':main()
