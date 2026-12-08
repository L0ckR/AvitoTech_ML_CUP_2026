"""Label-free sharp bounds for the frozen witness bonus with arbitrary binary relevance."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from ..release.submit import reconstruct_choice, choice
from ..release.features import TEST
from ..recent.release import apply, arrays, OUT as CURRENT
from ...choice_expert.evaluate import centered
from .test_coverage import WORK, KEYS

HERE=Path(__file__).resolve().parent
WEIGHTS=HERE.parent/'recent/submission.json'
FEATURES=WORK/'test-val.parquet'
PUBLIC_LAST=1790497920
DISCOUNT=1/np.log2(np.arange(301,dtype=float)+2)
IDCG=np.r_[0.,np.cumsum(DISCOUNT)]
SEED=91432


def ranks(scores,items):
    order=np.lexsort((items,-scores))
    rank=np.empty(len(scores),dtype='i4'); rank[order]=np.arange(len(order))
    tied=np.flatnonzero(np.diff(scores[order])==0)
    blocks={}
    if len(tied):
        for js in np.split(tied,np.flatnonzero(np.diff(tied)>1)+1):
            a,b=int(js[0]),int(js[-1]+1)
            blocks[(a,b,tuple(sorted(order[a:b+1].tolist())))]=order[a:b+1]
    return order,rank,blocks


def envelope(inc,dec=None):
    top=np.cumsum(np.sort(inc)[::-1])/IDCG[1:len(inc)+1]
    bottom=np.cumsum(np.sort(inc if dec is None else dec))/IDCG[1:len(inc)+1]
    return np.array([min(0.,bottom.min()),max(0.,top.max())])


def tied_exact(unstable,old,new,rank0,rank1):
    n=len(old);is_free=np.ones(n,dtype=bool);is_free[unstable]=False
    fixed=np.sort(DISCOUNT[rank1[is_free]]-DISCOUNT[rank0[is_free]])
    lows=np.r_[0.,np.cumsum(fixed)]
    highs=np.r_[0.,np.cumsum(fixed[::-1])]
    bounds=np.zeros(2,dtype=float)
    y=np.zeros(n,bool)
    # All discordant tie memberships are fixed by this small enumeration. Each
    # remaining item has either deterministic ranks, or zero DCG difference from
    # an identical tied block at precisely the same ranks in both score vectors.
    for mask in range(1<<len(unstable)):
        y[unstable]=[bool(mask & 1<<i) for i in range(len(unstable))]
        k=int(y.sum())
        r0=np.lexsort((y,-old))
        r1=np.lexsort((y,-new))
        contribution=DISCOUNT[:n]@(y[r1].astype(float)-y[r0].astype(float))
        start=int(k==0)
        counts=k+np.arange(start,len(lows))
        if len(counts):
            bounds[0]=min(bounds[0],np.min((contribution+lows[start:])/IDCG[counts]))
            bounds[1]=max(bounds[1],np.max((contribution+highs[start:])/IDCG[counts]))
    return bounds


def per_feed(old,new,items):
    n=len(old)
    o0,r0,b0=ranks(old,items);o1,r1,b1=ranks(new,items)
    lo0=r0.copy();hi0=r0.copy();lo1=r1.copy();hi1=r1.copy()
    involved=set()
    for base,other,lo,hi in [(b0,b1,lo0,hi0),(b1,b0,lo1,hi1)]:
        for key,where in base.items():
            if key not in other:
                lo[where]=key[0];hi[where]=key[1];involved.update(where.tolist())
    # Common tied blocks at the same positions give zero jointly for any positivity assignment.
    if not np.array_equal(o0,o1) or involved:
        deterministic=envelope(DISCOUNT[r1]-DISCOUNT[r0])
        if involved:
            disputed=np.array(sorted(involved))
            assert len(disputed)<=16
            outer=envelope(DISCOUNT[lo1]-DISCOUNT[hi0],DISCOUNT[hi1]-DISCOUNT[lo0])
            exact=tied_exact(disputed,old,new,r0,r1)
        else:
            exact=outer=deterministic
    else:
        exact=outer=deterministic=np.zeros(2)
    assert outer[0]<=exact[0]+1e-12 and outer[1]>=exact[1]-1e-12
    return exact,outer,deterministic,len(involved),len(b0),len(b1),np.count_nonzero(r0!=r1),int(o0[0]!=o1[0])


def exhaustive_check(old,new):
    n=len(old)
    masks=np.arange(1,2**n,dtype=np.int64)[:,None]
    y=((masks>>np.arange(n))&1).astype('i1')
    def value(s):
        order=np.lexsort((y,np.broadcast_to(-s,y.shape)),axis=1)
        return (np.take_along_axis(y,order,axis=1)@DISCOUNT[:n])/IDCG[y.sum(1)]
    differences=value(new)-value(old)
    return np.array([differences.min(),differences.max()])


def data():
    keys,base,starts,n,_=reconstruct_choice()
    ko,old,recent=arrays('test')
    assert ko.cast(keys.schema).equals(keys)
    receipt=json.loads(WEIGHTS.read_text())
    assert choice.digest(CURRENT)==receipt['sha256']
    w=receipt['calibration'];feed=keys['feed_id'].to_numpy()
    scores=apply(base,old,recent,feed,w)
    checked=pl.read_parquet(CURRENT).sort(KEYS)
    assert checked.select(KEYS).equals(keys)
    np.testing.assert_array_equal(checked['score'].to_numpy(),scores)
    sign=pl.read_parquet(FEATURES).sort(KEYS)
    assert sign.select(KEYS).equals(keys) and not sign['added'].null_count()
    added=sign['added'].to_numpy();assert added.dtype==bool
    np.testing.assert_array_equal(added,sign['val_witness'].to_numpy()&~(old|recent))
    # Existing coefficients expressed in the raw score units of the released two-bank model.
    bonus=w['coef'][2]/w['scale'][1]
    assert w['coef'][2]==0.04943350361268367 and w['scale'][1]==0.32396169079370213
    modified=(scores.astype(float)+bonus*centered(added.astype(float),starts,n)).astype('f4')
    meta=pl.read_parquet(str(TEST/'*.parquet'),columns=['feed_id','timestamp']).sort('feed_id')
    np.testing.assert_array_equal(meta['feed_id'].to_numpy(),feed[starts])
    ts=meta['timestamp'].to_numpy()
    public=ts<=PUBLIC_LAST
    assert public.sum()==8580 and ts[~public].min()>ts[public].max()
    return scores,modified,keys['item_id'].to_numpy(),starts,n,added,public,bonus


def main():
    old,new,items,starts,n,added,public,bonus=data()
    added_count=np.add.reduceat(added.astype('i4'),starts)
    exact=np.zeros((len(starts),2));outer=exact.copy();tie_by_id=exact.copy()
    extra=np.zeros((len(starts),5),'i4')
    for j,(a,count) in enumerate(zip(starts,n)):
        sl=slice(a,a+count)
        e,o,k,*x=per_feed(old[sl],new[sl],items[sl])
        exact[j],outer[j],tie_by_id[j],extra[j]=e,o,k,x
    rng=np.random.default_rng(SEED)
    eligible=np.flatnonzero((n<=14)&(exact[:,1]>0))
    selected=rng.choice(eligible,size=min(16,len(eligible)),replace=False)
    for j in selected:
        s=slice(starts[j],starts[j]+n[j])
        np.testing.assert_allclose(exhaustive_check(old[s],new[s]),exact[j],atol=2e-15,rtol=0)
    synthetic=120
    for j in range(synthetic):
        length=rng.integers(3,10)
        original=rng.integers(0,5,length).astype('f4')
        varied=original+rng.integers(0,2,length)
        expected=exhaustive_check(original,varied)
        numerical=per_feed(original,varied,np.arange(length))[0]
        np.testing.assert_allclose(numerical,expected,atol=2e-15,rtol=0)
    report={}
    for k,m in [('all',np.ones(len(public),bool)),('Public',public),('Private',~public)]:
        ex_mean=exact[m].mean(0)
        out_mean=outer[m].mean(0)
        report[k]={'feeds':int(m.sum()),'candidate_rows':int(n[m].sum()),'candidate_rows_first_witness':int(added_count[m].sum()),
                   'feeds_with_first_witness':int((added_count[m]>0).sum()),
                   'feeds_with_changed_order':int(((extra[:,3]>0)&m).sum()),'candidate_rows_changed_order':int(extra[m,3].sum()),
                   'feeds_with_changed_first':int(extra[m,4].sum()),'delta_full_ndcg_exact':ex_mean.tolist(),
                   'conservative_bound_with_rank_intervals':out_mean.tolist(),
                   'exact_vs_outer_lower_upper_slack':(np.array([ex_mean[0]-out_mean[0],out_mean[1]-ex_mean[1]])).tolist(),
                   'bound_with_fixed_itemid_tie_break':tie_by_id[m].mean(0).tolist(),
                   'feeds_with_disputed_ties':int(((extra[:,0]>0)&m).sum()),'candidates_in_disputed_ties':int(extra[m,0].sum()),
                   'tied_score_blocks_before':int(extra[m,1].sum()),'tied_score_blocks_after':int(extra[m,2].sum())}
    result={'effective_added_bonus_in_released_score_units':bonus,'score_after_bonus_dtype':'float32',
            'input_sha256':{'two_bank_release':choice.digest(CURRENT),'new_binary_features':choice.digest(FEATURES),
                            'release_recipe':choice.digest(WEIGHTS)},'archived_scores_exactly_reconstructed':True,
            'public_definition':{'first_chronological_feeds':8580,'included_last_timestamp':PUBLIC_LAST,'boundary_tie_split':False},
            'objective':'Equally weighted complete slates. Independent arbitrary nonempty binary target vector in each feed; tie rule ranks negatives first.',
            'bounds_order':['minimum','maximum'],'splits':report,
            'independent_exhaustive_checks':{'actual_changed_full_slates_n_at_most_14':len(selected),
               'synthetic_with_tied_integer_scores':synthetic,'seed':SEED}}
    (HERE/'test-bound.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    main()
