"""Ridge fit on the direct model residual for never-co-visited anchors."""
import ctypes as ct
import numpy as np
from scipy.sparse import csr_matrix
from .graph import WORK,RAW,PRIOR,SETS,K,HEAD,lookup,lib,ptr,load,report


def main():
    obj=lib();obj.shortlist.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*6
    obj.suppress.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*14
    obj.shortlist.restype=None;obj.suppress.restype=None
    with np.load(WORK/'ridge.npz') as f:
        head,tar,nb,beta,deg,degt=(f[k] for k in ('head','target','nb','joint','deg','degree'))
    old=np.load(PRIOR/'graph.npz')
    col=old['uit'];off=old['uoff'];n=len(off)-1
    a=csr_matrix((np.ones(len(col),'i4'),col,off),shape=(n,HEAD));g=(a.T.tocsr()@a).tocsr();g.sort_indices()
    near=np.full((HEAD,4),-1,'i4');strength=np.zeros((HEAD,4),'f4')
    obj.shortlist(HEAD,n,*ptr(g.indptr,g.indices,g.data,deg,near,strength))
    pop=np.load(RAW/'counts.npy',mmap_mode='r');mapping=np.full(len(pop),-1,'i4')
    mapping[tar]=np.arange(len(tar),dtype='i4');selfindex=lookup(tar,head)
    toff=np.r_[0,degt.cumsum()].astype('i4');temp=toff[:-1].copy();docs=np.empty(int(toff[-1]),'i4')
    raw=np.memmap(RAW/'edges.bin','i4','r').reshape(-1,2)
    obj.fill(len(raw),*ptr(raw,mapping,temp,docs));np.testing.assert_array_equal(temp,toff[1:])
    del mapping
    t=csr_matrix((np.ones(len(docs),'i4'),docs,toff),shape=(len(tar),n))
    sn=np.full(nb.shape,-1,'i4');sb=np.zeros(beta.shape,'f4')
    for i in range(0,len(tar),2048):
        s=slice(i,i+2048);co=(t[s]@a).tocsr();co.sort_indices()
        obj.suppress(co.shape[0],n,*ptr(degt[s],selfindex[s],co.indptr,co.indices,g.indptr,g.indices,g.data,
                      deg,near,strength,nb[s],beta[s],sn[s],sb[s]))
        if i%65536==0:print('suppressor',i,len(tar),flush=True)
    assert np.isfinite(sb).all() and not ((sn==selfindex[:,None])&(sn>=0)).any()
    np.savez(WORK/'suppression.npz',neighbors=sn[:,:8],weights=sb[:,:8])
    report('suppression.json',dict(ids_with_suppressor=int((sn[:,0]>=0).sum()),edges=int((sn>=0).sum()),
           negative=int((sb<0).sum()),positive=int((sb>0).sum()),shortlist_per_positive_anchor=4,per_target=8))
    score(head,tar,sn,sb)


def score(head,tar,sn,sb):
    obj=lib()
    for name in SETS:
        d=load(name);h=lookup(d['history_id'],head);h[np.arange(128)>=d['hlen'][:,None]]=-1
        ix=lookup(d['item'],tar);perm=np.load(WORK/(name+'-foreign.npy'))
        ctx=d['ctx'];ordr=np.argsort(ctx,kind='stable').astype('i4');off=np.r_[0,np.bincount(ctx,minlength=len(h)).cumsum()].astype('i4')
        val=np.zeros((len(ix),6),'f4');obj.score(len(h),HEAD,*ptr(off,ordr,ix,h,perm,sn,sb,sb,val))
        np.save(WORK/(name+'-suppress.npy'),val[:,[0,3]])
        print(name,'additional weak links',int((val[:,2]>0).sum()),flush=True)


def replay():
    with np.load(WORK/'ridge.npz') as z:head=z['head'];tar=z['target']
    with np.load(WORK/'suppression.npz') as z:
        sn=np.full((len(tar),K),-1,'i4');sb=np.zeros((len(tar),K),'f4')
        sn[:,:8]=z['neighbors'];sb[:,:8]=z['weights']
    score(head,tar,sn,sb)


if __name__=='__main__':main()
