"""Reproduce the stored source relation on native menus, and audit identities and times of substitutes."""
import numpy as np

from ..data import Shard,parts,vectors,candidate,ARCHIVE,normalize
from .fit import WORK,SOURCE,write,NR
from .infer import feature


def main():
    rng=np.random.default_rng(699199)
    r=np.load(SOURCE/'roster.npy'); off=np.load(SOURCE/'offset.npy')
    vals=np.load(SOURCE/'real.npy',mmap_mode='r');bank=vectors('train')
    choose=np.sort(rng.choice(np.flatnonzero(r[:,7]==2),64,replace=False)); checked=0;error=0.
    for j in choose:
        p,g,_,_,a,b,repl,sp,n,*_=r[j];sh=Shard('train',int(p));ss=np.arange(n+1)
        c=candidate(sh,g,ss,bank)
        _,xx=feature(c,c['u'][[a]],c['cat'][[a]],c['u'][[a]]@normalize(sh.user[g]))
        x=xx[0,ss!=a];y=vals[off[j]:off[j+1],:NR]
        error=max(error,float(np.max(np.abs(x-y))));np.testing.assert_allclose(x,y,atol=3e-6,rtol=1e-6);checked+=len(x)
    d=np.load(ARCHIVE);keys=d['f'][d['off'][:-1]]; anc=np.load(WORK/'val-anchors.npz')
    n=len(keys)
    chosen={}
    for name in ('own','donor','old'):
        for k in np.flatnonzero(anc[name].ravel()>=0)[::97]:
            j,slot=divmod(k,4);peer,pick=divmod(int(anc[name][j,slot]),128)
            chosen[(name,j,slot)]=(peer,pick)
    need=np.unique([j for _,j,_ in chosen]+[j for j,_ in chosen.values()]);data={}
    for part in parts('val'):
        sh=Shard('val',part); rows=np.searchsorted(keys,sh.feed)
        for g in np.flatnonzero(np.isin(rows,need)):
            j=rows[g];data[j]=(sh.uid[g],sh.timestamp[g],sh.hid[g,:sh.hlen[g]].copy(),sh.hcat[g].copy(),
                                sh.htype[g].copy(),sh.hsource[g].copy(),sh.hidx[g].copy())
    for (name,i,k),(q,l) in chosen.items():
        u,t,ii,c,e,s,idx=data[i];uu,tt,jj,cc,ee,ss,jdx=data[q]
        assert ii[k]>0 and jj[l]>0 and cc[l]==c[k] and (idx[k]>=0)==(jdx[l]>=0)
        if name=='own':assert (i,k)==(q,l)
        if name=='donor':assert uu!=u and tt<t and jj[l] not in ii and (ee[l],ss[l])==(e[k],s[k])
        if name=='old':assert q==i and l>=8 and jj[l]!=ii[k]
    write('audit',dict(known_source_pairs=len(choose),known_source_candidate_rows=checked,
                       max_difference_stored_conditional_columns=error,official_anchor_assignments_checked=len(chosen),
                       official_menus_read=len(data),errors=0))
if __name__=='__main__':main()
