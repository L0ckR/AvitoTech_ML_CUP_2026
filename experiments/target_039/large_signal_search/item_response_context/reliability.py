"""Does the same exact listing reproduce a response direction in a separate earlier source period?"""
import numpy as np
from .bank import WORK,DT,save


def main():
    raw=np.memmap(WORK/'grouped.bin',dtype=DT,mode='r');case=np.load(WORK/'matches.npz');c,q=case['case'],case['control']
    src=np.load(WORK/'docs.npz');t=src['time'];u=src['uid']
    lhs,rhs=raw[c],raw[q];item=lhs['item'];cat=lhs['cat'];delta=(lhs['x']-rhs['x']).astype('f8')
    assert np.all(u[lhs['doc']]!=u[rhs['doc']])
    # Each source buyer supplies at most one outcome to each listing.
    pairkey=(np.r_[item,item].astype('u8')<<np.uint64(32))|np.r_[lhs['doc'],rhs['doc']].astype('u8')
    same_item_buyer_reused=int(len(pairkey)-np.unique(pairkey).size)
    cutoff=1789344000
    left=(np.maximum(t[lhs['doc']],t[rhs['doc']])<cutoff)
    right=(np.minimum(t[lhs['doc']],t[rhs['doc']])>=cutoff)
    # Use the early-only category norm and mean; later outcomes serve only as evaluation.
    group=cat.clip(0,127);cn=np.bincount(group[left],minlength=128).clip(1)
    center=np.stack([np.bincount(group[left],weights=v[left],minlength=128)/cn for v in delta.T],axis=1)
    scale=(delta[left]**2).mean(0)**.5;scale=scale.clip(.035)
    d=(delta-center[group])/scale
    union,ix=np.unique(item,return_inverse=True);n=len(union)
    def means(mask,v):
        num=np.bincount(ix[mask],minlength=n);a=np.column_stack([np.bincount(ix[mask],weights=f[mask],minlength=n)/num.clip(1) for f in v.T]);return num,a
    n1,a=means(left,d);n2,b=means(right,d)
    rng=np.random.default_rng(192354)
    sign=rng.choice([-1.,1.],size=len(d))
    _,sham=means(left,d*sign[:,None])
    ccat=np.zeros(n,'i1');ccat[ix]=cat
    ids=np.flatnonzero((n1>0)&(n2>0));fkeys=ccat[ids].astype(int)*9+np.digitize(n1[ids],[1,2,4,8,16,32,64])
    other=ids.copy()
    for k in np.unique(fkeys):
        kk=np.flatnonzero(fkeys==k);o=kk[np.argsort(rng.random(len(kk)))]
        other[o]=ids[np.roll(o,1)]
    matched=other!=ids;ids=ids[matched];other=other[matched]
    def accuracy(m):return float(np.mean((m>1e-9)+.5*(abs(m)<=1e-9)))
    out={}
    for label,hit in [('at_least_one',np.ones(len(ids),bool)),('at_least_two_each',(n1[ids]>=2)&(n2[ids]>=2)),('at_least_four_each',(n1[ids]>=4)&(n2[ids]>=4))]:
        jj=ids[hit];oo=other[hit]
        def product(x):
            prod=x*b[jj]
            return {'accuracy':accuracy(prod.sum(1)),'fieldwise_sign_f1_to_f5':[accuracy(col) for col in prod.T],
                    'mean_product':float(prod.sum(1).mean())}
        out[label]={'listings':len(jj),'early_comparisons':int(n1[jj].sum()),'later_comparisons':int(n2[jj].sum()),
                    'true':product(a[jj]),'foreign_id':product(a[oo]),'flipped_roles':product(sham[jj])}
    save('reliability',dict(cutoff=cutoff,early_pairs=int(left.sum()),later_pairs=int(right.sum()),pairs_straddling_cut=int((~(left|right)).sum()),
                            repeated_buyer_item_assignments=same_item_buyer_reused,groups=out))


if __name__=='__main__':main()
