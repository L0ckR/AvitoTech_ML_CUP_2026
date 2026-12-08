"""Match same-item source outcomes and score new recipients without target labels."""
import ctypes
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.spatial import cKDTree

from ..extract import query_context
from ..stage import BANK, CUT, WORK as CONTEXT, QUERY, onefile
from .stage import HERE, WORK, TRAJ, TAGS, RECORD


def ptr(x):return ctypes.c_void_p(x.ctypes.data)


def sham(shown, count, cats, fields):
    accepted=np.flatnonzero((count>0)&(cats>=0))
    rng=np.random.default_rng(7319)
    shuffled=rng.permutation(accepted)
    log=lambda v:np.floor(np.log2(np.maximum(v,1))).astype('i4')
    key=np.column_stack((cats,log(shown),log(count)))
    z=key[shuffled]
    ordered=shuffled[np.lexsort(z.T[::-1])]
    cut=np.flatnonzero((np.diff(key[ordered],axis=0)!=0).any(1))+1
    perm=np.full(len(count),-1,'i4')
    scale=np.maximum(fields[accepted].std(axis=0),.01)
    for g in np.split(ordered,cut):
        if len(g)<2:continue
        x=fields[g]/scale
        distances,ix=cKDTree(x).query(x,k=min(8,len(g)))
        pairs=[]
        for a in range(len(g)):
            for d,b in zip(distances[a],ix[a]):
                if a<b:pairs.append((d,a,b))
        for _,a,b in sorted(pairs):
            if perm[g[a]]<0 and perm[g[b]]<0:
                perm[g[a]],perm[g[b]]=g[b],g[a]
        rem=g[perm[g]<0]
        # Get a complete matching where local shortlists overlap heavily.
        rem=rem[np.argsort(fields[rem,0])]
        for a,b in zip(rem[::2],rem[1::2]):perm[a],perm[b]=b,a
    chosen=np.flatnonzero(perm>=0)
    assert np.array_equal(key[chosen],key[perm[chosen]]) and np.all(perm[chosen]!=chosen)
    return perm


def old_observations(terms,rr,cut):
    previous=Path('/tmp/avito-conditional-audience')
    pairs=pl.read_parquet(previous/'pairs.parquet')
    if cut==CUT:pairs=pairs.filter(pl.col('split')=='early')
    roster=pl.read_parquet(previous/'roster.parquet').sort('doc')
    f=roster['feed_id'].to_numpy()
    dmap=onefile(CONTEXT,'docmap')
    pd=dmap[f[pairs['positive'].to_numpy()]]
    term_ids=pairs['item_id'].to_numpy()
    ix=np.searchsorted(terms,term_ids).clip(max=len(terms)-1)
    keep=(terms[ix]==term_ids)&(pd>=0)
    original=np.unique((ix[keep].astype('u8')<<32)|pd[keep].astype('u8'))
    current=(rr[:,0].astype('u8')<<32)|rr[:,1].astype('u8')
    assert len(np.unique(current))==len(current)
    return dict(previous_eligible_queried_cases=len(original),matched_cases=len(rr),
                matched_unique_prior_negative_displays=int(np.sum(rr[:,2:]>=0)),
                cases_used_before=int(np.isin(current,original).sum()),
                exact_items=int(np.unique(rr[:,0]).size),
                exact_items_without_any_previous_contrast=int((~np.isin(np.unique(rr[:,0]),np.unique(ix[keep]))).sum()))


def main():
    term_ids=onefile(WORK,'terms');n=len(term_ids)
    raw=np.memmap(WORK/'events.bin',mode='r',dtype=RECORD)
    lib=ctypes.CDLL(str(WORK/'kernels.so'))
    P=ctypes.c_void_p
    lib.match.argtypes=[P,ctypes.c_longlong,P,P,ctypes.c_int,ctypes.c_char_p];lib.match.restype=ctypes.c_longlong
    lib.score.argtypes=[ctypes.c_int,*([P]*9)];lib.score.restype=None
    donor=onefile(CONTEXT,'donor-vector');state=onefile(CONTEXT,'donor-state')
    ts=onefile(BANK,'source-timestamp');uid=onefile(BANK,'source-uid')
    assert len(np.unique(uid))==len(uid) and np.all(uid>0)
    permit=np.ones(n,'u1');report={}
    for mode,cut in [('full',2**31-1),('early',CUT)]:
        bank_path=WORK/(mode+'-matched.bin')
        num=lib.match(ptr(raw),len(raw),ptr(ts),ptr(permit),cut,str(bank_path).encode())
        rr=np.fromfile(bank_path,'i4').reshape(-1,7)
        assert num==len(rr) and (np.diff(rr[:,0])>=0).all()
        count=np.bincount(rr[:,0],minlength=n)
        off=np.r_[0,count.cumsum(dtype='i8')]
        rep=old_observations(term_ids,rr,cut)
        prof=np.load(WORK/f'profiles-{mode}.npz')
        perm=sham(prof['shown'],count,prof['cat'],prof['fields'])
        rep['eligible_with_sham']=int((perm>=0).sum())
        np.save(WORK/f'{mode}-count.npy',count.astype('i4'))
        np.save(WORK/f'{mode}-perm.npy',perm)
        rep['max_donor_t_used']=int(ts[ts<cut].max())
        report[mode]=rep
        def calculate(name,split,feeds,group,item,users=None):
            u,h,t,buyer=query_context(split,feeds)
            if users is not None:np.testing.assert_array_equal(users,buyer)
            assert t.min()>ts[ts<cut].max()
            assert not np.intersect1d(buyer[buyer>0],uid[ts<cut]).size
            term=np.searchsorted(term_ids,item).astype('i4')
            np.testing.assert_array_equal(term_ids[term],item)
            group=group.astype('i4',copy=False)
            def values(term):
                score=np.zeros(len(term),'f4')
                lib.score(len(score),ptr(group),ptr(term),ptr(u),ptr(h),ptr(donor),ptr(state),ptr(off),ptr(rr),ptr(score))
                assert np.isfinite(score).all()
                return score
            p=perm[term]
            np.savez(WORK/f'{name}.npz',real=values(term),sham=values(p),common=p>=0,count=count[term].astype('i4'))
        if mode=='full':
            z=pl.read_parquet(QUERY/'witness.parquet',columns=['feed_id','item_id'])
            f=z['feed_id'].to_numpy();feeds,group=np.unique(f,return_inverse=True)
            calculate('val','val',feeds,group,z['item_id'].to_numpy())
        else:
            for tag in TAGS:
                roster=onefile(TRAJ/tag,'roster');key=roster[:,[2,2,3,3]].ravel()
                feeds,group=np.unique(key,return_inverse=True)
                buyers=roster[:,[4,4,5,5]].ravel()
                expected=buyers[np.unique(key,return_index=True)[1]]
                calculate(tag,'train',feeds,group,roster[:,[0,1,1,0]].ravel(),expected)
        print(mode,rep,flush=True)
    (HERE/'matching.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
