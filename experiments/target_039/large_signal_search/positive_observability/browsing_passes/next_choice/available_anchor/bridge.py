"""Replace source A with the pre-slate history on the identical held menus, candidates and target B."""
import numpy as np

from ..data import Shard,vectors,candidate,normalize
from ..fit import measures
from .fit import WORK,SOURCE,NC,NR,write
from .infer import feature,transport


def main():
    model=np.load(WORK/'model.npz');roster=np.load(SOURCE/'roster.npy');off=np.load(SOURCE/'offset.npy')
    labels=np.load(SOURCE/'label.npy');common=np.load(SOURCE/'common.npy',mmap_mode='r')
    truth=np.load(SOURCE/'real.npy',mmap_mode='r')
    chosen=np.flatnonzero(roster[:,7]==2);sz=roster[chosen,8];ptr=np.r_[0,sz.cumsum()]
    groups=np.repeat(np.arange(len(sz),dtype='i4'),sz)
    scores={k:np.zeros(ptr[-1],'f4') for k in ('plain','actual','previous1','previous4')}
    ctr,scale,coef=[model['real_'+k] for k in ('center','scale','coef')]
    bank=vectors('train');last=-1; count=0; exact=0; indices=np.zeros(ptr[-1],'i4')
    for j,jj in enumerate(chosen):
        part,g,_,_,a,b,repl,split,n,*_=roster[jj]
        if part!=last:sh=Shard('train',int(part));last=part
        sl=slice(off[jj],off[jj+1]);to=slice(ptr[j],ptr[j+1]);idx=np.arange(n+1);idx=idx[idx!=a]
        indices[to]=np.arange(off[jj],off[jj+1])
        c=candidate(sh,g,idx,bank)
        static=np.clip((common[sl,:18]-ctr[:18])/scale[:18],-6,6)@coef[:18]
        scores['plain'][to]=static
        scores['actual'][to]=static+np.clip((truth[sl,:NR]-ctr[NC:])/scale[NC:],-6,6)@coef[NC:]
        slots=np.arange(min(4,int(sh.hlen[g])));ids=sh.hid[g,slots];anc=sh.hidx[g,slots]
        active=ids>0;count+=int(any(active))
        if len(slots):
            unit=normalize(bank[anc.clip(0)]);unit[anc<0]=0
            _,x=feature(c,unit,sh.hcat[g,slots],unit@normalize(sh.user[g]))
            rel=np.clip((x-ctr[NC:])/scale[NC:],-6,6)@coef[NC:]
            ci=sh.iid[sh.offset[g]+idx];ok=ids[:,None]!=ci[None,:]
            mu=(rel*ok).sum(1)/np.maximum(1,ok.sum(1));rel-=mu[:,None].astype('f4');rel[~ok]=0
            first=sh.offset[g]+a;exact+=int(ids[0]==sh.iid[first])
        else:rel=np.empty((0,len(idx)),'f4')
        for k in (1,4):
            scores['previous'+str(k)][to]=static+transport(static,rel,active,k)
    y=labels[indices];receipt={k:measures(v,ptr,groups,y) for k,v in scores.items()}
    receipt.update(menus_with_known_anchor=count,last_exactly_equals_source_A=exact)
    write('held-anchor-transport',receipt);print(receipt,flush=True)
if __name__=='__main__':main()
