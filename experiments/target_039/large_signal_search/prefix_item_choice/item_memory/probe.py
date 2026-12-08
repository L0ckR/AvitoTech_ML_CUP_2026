import ctypes,json,subprocess
import numpy as np
from .stage import WORK,HERE,SOURCE,SUP
from pathlib import Path
OWN=Path('/tmp/avito-prefix-item-choice-r02')

def permutation(e,n,st,degree,seed):
    group=(e[st,5].astype('i8')*4097+e[st,4])*32+degree
    rng=np.random.default_rng(seed);ord=np.lexsort((rng.random(len(n)),group));sg=group[ord]
    start=np.r_[0,np.flatnonzero(sg[1:]!=sg[:-1])+1];size=np.diff(np.r_[start,len(ord)])
    dest=np.empty(len(e),'i4')
    for p,m in zip(start,size):
        js=ord[p:p+m];mx=int(n[js].max());total=int(n[js].sum())
        assert mx<=total-mx
        ix=np.concatenate([np.arange(st[j],st[j]+n[j],dtype='i4') for j in js])
        dest[ix]=np.roll(ix,int(rng.integers(mx,total-mx+1)))
    assert np.all(e[:,3]!=e[dest,3]) and np.all(e[:,4:]==e[dest,4:])
    return dest

def main():
    subprocess.run(['g++','-O3','-mavx2','-fPIC','-shared',str(HERE/'probe.cpp'),'-o',str(WORK/'probe.so')],check=True)
    fn=ctypes.CDLL(str(WORK/'probe.so')).calculate;fn.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*8;fn.restype=None
    e=np.load(WORK/'events.npy',mmap_mode='r')
    z=np.load(WORK/'states.npy').astype('f4')
    norms=np.linalg.norm(z,axis=1);assert abs(norms-1).max()<.001;z/=norms[:,None]
    qs=np.ascontiguousarray(np.load(OWN/'states-ordered.npy'),'f4')
    tbank=np.load(OWN/'items-ordered.npy',mmap_mode='r')
    known=np.linalg.norm(qs,axis=1)>.5;vc=np.load(SOURCE/'val-candidate.npy');codes=np.load(SOURCE/'val-codes.npy')[vc]
    raw=np.load(SUP/'val/item.npy')
    feed=np.repeat(np.arange(len(qs),dtype='i4'),np.load(SUP/'val/size.npy'))
    items,st,n=np.unique(e[:,3],return_index=True,return_counts=True)
    ix=np.searchsorted(items,raw).clip(max=len(items)-1).astype('i4')
    keep=(items[ix]==raw)&known[feed];covered_items=items[ix]==raw;actual=ix.copy();ix[~keep]=-1
    off=np.r_[st,len(z)].astype('i8');degree=np.floor(np.log2(n)).astype('i4')
    held=(~np.load(SOURCE/'organic-fit.npy')[e[:,0]]).astype('u1')
    old=np.load(WORK/'perm.npy');out={}
    def predict(perm):
        v=np.zeros((len(raw),4),'f4')
        args=[ix,feed,off,perm,held,z,qs,v];fn(len(raw),*[a.ctypes.data for a in args]);return v
    out['real']=predict(np.arange(len(e),dtype='i4'));out['sham']=predict(old)
    ref=np.zeros((len(raw),4),'f4')
    for seed in [861778,861781,861782,861785]:ref+=predict(permutation(e,n,st,degree,seed))/4
    out['peer']=ref
    groups=(e[st,5].astype('i8')*4097+e[st,4])*32+degree
    _,g=np.unique(groups,return_inverse=True)
    group_n=np.bincount(g,weights=n)
    sums=np.add.reduceat(z,st,axis=0);summed=np.zeros((max(g)+1,64),'f4')
    np.add.at(summed,g,sums);mu=(summed[g]-sums)/(group_n[g]-n)[:,None]
    assert (group_n[g]>n).all()
    source=np.zeros(len(raw),'f4');common=np.zeros(len(raw),'f4')
    for j in range(0,len(raw),16000):
        sl=slice(j,j+16000);source[sl]=np.einsum('ij,ij->i',qs[feed[sl]],tbank[vc[sl]].astype('f4'))
        common[sl]=np.einsum('ij,ij->i',qs[feed[sl]],mu[actual[sl]].astype('f4'))*keep[sl]
    out.update(degree=np.where(keep,n[actual],0).astype('i4'),direct=source,pool=common,history=known[feed],covered=keep)
    np.savez(WORK/'scored.npz',**out)
    audit=dict(known_query_rows=int(known[feed].sum()),covered_known_queries=int(keep.sum()),fallback_without_history=int((covered_items&~known[feed]).sum()),
        train_val_same_fine_code=float(np.mean(codes[keep]==e[st[actual[keep]],4])),
        degree_quantiles=np.quantile(n[actual[keep]],[0,.25,.5,.75,.90,.99,1]).tolist(),canonical_query_norm_max=float(abs(np.linalg.norm(qs[known],axis=1)-1).max()))
    now=np.random.default_rng(512).choice(np.flatnonzero(keep),100,replace=False);err=0
    for j in now:
        rows=np.arange(off[ix[j]],off[ix[j]+1]);query=qs[feed[j]].astype(float)
        for arm,p in [('real',rows),('sham',old[rows])]:
            d=np.sort(z[p].astype(float)@query)[::-1]
            err=max(err,float(abs(out[arm][j,1]-d[:3].mean())))
    assert err<1e-5;audit['max_top3_bruteforce_error']=err
    print(audit,flush=True);(HERE/'scores-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
if __name__=='__main__':main()
