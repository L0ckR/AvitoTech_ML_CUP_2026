"""Independent raw nearest-neighbor, exact common shift and protected interleaving checks."""
import ctypes
from itertools import combinations
import numpy as np
from .data import WORK,ARCHIVE,Shard,vectors,parts,save


def ordered_dc(y,order):
    return float(np.sum(y[order]/np.log2(np.arange(len(y))+2)))


def brute(s,u,y,marked,all_merges=False):
    native=np.lexsort((u,y,-s));disc=np.sum(1/np.log2(2+np.arange(int(y.sum()))))
    high=np.flatnonzero(marked);lo=np.flatnonzero(~marked)
    crossings=np.unique((s[lo,None].astype('f8')-s[high].astype('f8')).ravel())
    crossings=np.unique(np.r_[0.,crossings[crossings>=0]])
    mid=np.r_[0.,(crossings[1:]+crossings[:-1])/2,crossings[-1]+1.,crossings]
    best=max(ordered_dc(y,np.lexsort((u,y,-(s.astype('f8')+m*marked)))) for m in mid)/disc
    if not all_merges:return best,None
    a=native[marked[native]];b=native[~marked[native]];order=np.empty(len(s),'i4');val=-np.inf
    for slots in combinations(range(len(s)),len(a)):
        mask=np.zeros(len(s),bool);mask[list(slots)]=True;order[mask]=a;order[~mask]=b;val=max(val,ordered_dc(y,order))
    return best,val/disc


def main():
    rng=np.random.default_rng(651173);d=dict(np.load(ARCHIVE));z=dict(np.load(WORK/'val.npz'))
    f,s,i,y,off=(d[k] for k in ('f','b','i','y','off'));sz=np.diff(off);ff=f[off[:-1]];gf=z['g']
    all_scores=np.load(WORK/'val-scores.npz');a,bb,fa=z['a'],z['b'],z['fake']
    split_err=0.
    for k,c in [('full',bb),('basic',bb),('sham',fa)]:
        shift=all_scores[k];used=np.zeros(len(y),bool);used[a]=used[c]=True
        assert np.array_equal(shift[a],shift[c]) and np.all(shift[~used]==0)
        split_err=max(split_err,float(np.max(abs(((s[a]+shift[a])-(s[c]+shift[c]))-(s[a].astype('f8')-s[c])))))
    bank=vectors('val');sample=set(rng.choice(len(ff),128,replace=False));nr=0;miss=0;changed=0;vecerr=0.
    for p in parts('val'):
        sh=Shard('val',p)
        for g,key in enumerate(sh.feed):
            j=np.searchsorted(ff,key)
            if j not in sample:continue
            sl=np.arange(sh.offset[g],sh.offset[g+1]);cid=sh.iid[sl];cats=sh.cat[sl];idx=sh.idx[sl]
            raw=np.ascontiguousarray(bank[np.maximum(idx,0)],dtype='f8');raw[idx<0]=0;norm=np.linalg.norm(raw,axis=1);u=raw/np.maximum(norm[:,None],1.)
            near=np.full(len(idx),-1,'i4');dist=np.zeros(len(idx))
            for h in range(len(idx)):
                if norm[h]==0:continue
                possible=np.flatnonzero((cats==cats[h])&(norm>0)&(cid!=cid[h]))
                if not len(possible):continue
                scores=u[possible]@u[h];w=np.lexsort((cid[possible],-scores))[0]
                if scores[w]>=.90:near[h]=possible[w];dist[h]=scores[w]
            truth={tuple(sorted((cid[h],cid[m]))) for h,m in enumerate(near) if m>=0 and near[m]==h}
            mask=(gf==j);mapping={tuple(sorted((i[l],i[r]))) for l,r in zip(a[mask],bb[mask])}
            miss+=len(truth.symmetric_difference(mapping));nr+=len(truth)
            assert np.array_equal(np.sort(bb[mask]),np.sort(fa[mask]))
            for l,r in zip(a[mask],fa[mask]):
                xidx,yidx=np.flatnonzero(cid==i[l]).item(),np.flatnonzero(cid==i[r]).item()
                assert cats[xidx]==cats[yidx]
            changed+=int(np.sum(bb[mask]!=fa[mask]))
    assert miss==0 and split_err<1e-12
    fun=ctypes.CDLL(str(WORK/'bound.so')).ceilings;fun.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*5;fun.restype=None
    has=np.zeros(len(y),bool);t=y[a]+y[bb]>0;has[a[t]]=has[bb[t]]=True
    eligible=np.flatnonzero((np.add.reduceat(has,off[:-1])>0)&(sz<=85))
    ee=0.;cases=0;synthetic=0
    def check(ids,score,label,mask,both):
        out=np.zeros(2);args=[np.ascontiguousarray(score,'f4'),np.ascontiguousarray(ids,'i4'),np.ascontiguousarray(label,'u1'),np.ascontiguousarray(mask,'u1'),out]
        fun(len(ids),*[v.ctypes.data for v in args]);v=brute(args[0],ids,label,mask,both)
        return max(abs(out[i]-u) for i,u in enumerate(v) if u is not None)
    for j in rng.choice(eligible,48,replace=False):
        rr=np.arange(off[j],off[j+1]);ee=max(ee,check(i[rr],s[rr],y[rr],has[rr],False));cases+=1
    for _ in range(30):
        n=10;lab=np.zeros(n,'u1');lab[rng.choice(n,3,replace=False)]=1;target=rng.integers(0,2,n).astype(bool)
        ee=max(ee,check(np.arange(n),rng.integers(-2,3,n),lab,target,True));synthetic+=1
    assert ee<1e-10
    save('audit',dict(native_menus=len(sample),native_double_precision_pairs=nr,pair_symmetric_difference=miss,
        changed_pairs_checked=changed,member_gap_error=split_err,brute_native_oracle_menus=cases,
        tied_synthetic_oracle_cases=synthetic,max_oracle_error=ee))

if __name__=='__main__':main()
