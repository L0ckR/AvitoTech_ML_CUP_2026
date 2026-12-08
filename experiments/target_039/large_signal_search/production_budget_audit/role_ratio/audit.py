"""Recompute sample history8 values from distinct buyer/shard postings and cross-fitted rates directly."""
from collections import Counter
from math import comb
import numpy as np
from ..stage import WORK as RAW
from .stage import WORK,save
from .ratio import fields,bands,ratio

def main():
    p=np.load(WORK/'profile.npz');s=np.load(WORK/'scores.npz');ix=p['all_index'];H=s['512_h'].astype('f8');v=s['512_v'].astype('f8')
    rng=np.random.default_rng(2011019)
    bins=np.searchsorted([.001,2,8,32,128],H,side='right')
    selected=np.sort(np.concatenate([rng.choice(np.flatnonzero(bins==j),16,replace=False) for j in np.unique(bins)]))
    globalids=ix[selected];counts=[Counter() for _ in selected];K=len(selected)
    shift=np.uint64(32);lo=globalids.astype('u8')<<shift;hi=(globalids+1).astype('u8')<<shift
    for j in range(512):
        with np.load(RAW/'strict-parts'/f'{j:03d}.npz') as z:users=z['hist']
        a=np.searchsorted(users,lo);b=np.searchsorted(users,hi)
        for ctr,i,k in zip(counts,a,b):
            if k>i:ctr.update((users[i:k]&np.uint64(0xffffffff)).tolist())
    full=np.load(RAW/'real512-counts.npz')['history8_equivalent'][globalids]
    oracle=[sum(1-comb(512-m,8)/comb(512,8) for m in cc.values()) for cc in counts]
    err=float(np.max(np.abs(full-oracle)));assert err<1.e-8
    exact=np.array([len(cc) for cc in counts]);over=64*full-exact
    assert np.all(over>-1.e-7)
    cc,f4,f5,rec=fields(p);fold=((p['terms'].astype('u8')*np.uint64(11400714819323198485))>>np.uint64(62)).astype('i4')
    x=np.load(RAW/'real512-counts.npz')['history8_equivalent'][ix]*64;ex=v+.5
    same=cc*32+bands(v);fine=((same*5+f4)*5+f5)*4+rec
    r,sh,lam,perm=ratio(v,x,(cc,f4,f5,rec),fold,627391)
    rr=[]; place=[]
    for j in selected[::4]:
        train=fold!=fold[j]
        pred=(x[train].sum()+1)/(ex[train].sum()+1)
        for group,n in [(cc,256),(same,256),(fine,128)]:
            m=train&(group==group[j]);pred=(x[m].sum()+n*pred)/(ex[m].sum()+n)
        pred=max(pred,1e-4)
        def calc(h):return np.log((h+4*pred)/(ex[j]+4))-np.log(pred) if h+v[j]>0 else 0.
        rr.append(abs(calc(x[j])-r[j]));place.append(abs(calc(x[perm[j]])-sh[j]))
    assert max(rr+place)<1e-6 and np.array_equal(s['512_ratio'],r)
    save('audit',dict(sample_ids=len(selected),across_shards=512,history8_equivalent_max_abs_error=err,
       historical_users_ever_seen_in_sample=int(exact.sum()),sum_64_times_H8=float(full.sum()*64),
       items_with_scaled_H8_larger_than_distinct=int((over>1.e-7).sum()),max_pseudocount_over_distinct=float(over.max()),
       reference_priors_and_placebos_checked=len(rr),real_max_abs_error=max(rr),matched_sham_max_abs_error=max(place)))
if __name__=='__main__':main()
