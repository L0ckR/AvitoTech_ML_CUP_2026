"""Prospective item-ID replication with disjoint buyer partitions and no validation labels."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest
from ..market.graph import RAW_VAL

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-observed-item-conversion')
STRENGTH=8


def category_lookup(terms):
    frame=(pl.scan_parquet(str(RAW_VAL/'impressions/*.parquet')).select('item_id','category_id')
        .explode('item_id','category_id').group_by('item_id')
        .agg(pl.col('category_id').first().alias('cat'),pl.col('category_id').n_unique().alias('nc'))
        .sort('item_id').collect())
    np.testing.assert_array_equal(frame['item_id'].to_numpy(),terms)
    return np.where(frame['nc'].to_numpy()==1,frame['cat'].to_numpy(),-1)


def checks(arr):
    assert not (arr<0).any()
    assert np.all(arr[:,0]>=arr[:,1]) and np.all(arr[:,2]>=arr[:,1])
    assert np.all(arr[:,3]<=arr[:,1]) and np.all(arr[:,4]>=arr[:,3])
    assert np.all(arr[:,5]<=arr[:,3]) and np.all(arr[:,6]<=arr[:,3])
    assert np.all(arr[:,8]<=arr[:,5]) and np.all(arr[:,9]<=arr[:,6])


def bins(x):
    return np.floor(np.log2(np.maximum(1,x))).astype('i4')


def ratio_bin(num,den):
    return np.searchsorted([1.00001,1.25,1.5,2.,3.,5.],num/np.maximum(1.,den)).astype('i4')


def cells(cat,a):
    # Coarse prior for past event prevalence. All columns are from the early buyer partition.
    code=cat.astype('i8')+1
    for v,cardinal in [(bins(a[:,0]),32),(bins(a[:,3]),32),
                        (ratio_bin(a[:,4],a[:,3]),8),(ratio_bin(a[:,2],a[:,1]),8)]:
        assert v.max()<cardinal
        code=code*cardinal+v
    return np.unique(code,return_inverse=True)[1]


def exclude_current(group,yes,n,prior,strength):
    den=np.bincount(group,weights=n)[group]-n
    num=np.bincount(group,weights=yes)[group]-yes
    return (num+strength*prior)/(den+strength)


def predictions(a,category,group):
    y,n=a[:,5].astype(float),a[:,3].astype(float)
    glob=(y.sum()-y+.5)/(n.sum()-n+1)
    cat=exclude_current(category+1,y,n,glob,50)
    pop=exclude_current(group,y,n,cat,32)
    out={'global':glob,'category':cat,'category_audience_repeats':pop}
    for m in (2,STRENGTH,32):
        out['conversion_'+str(m)]=(a[:,5]+m*pop)/(a[:,3]+m)
        out['placebo_'+str(m)]=(a[:,6]+m*pop)/(a[:,3]+m)
    return out


def loss(prob,yes,n):
    p=prob.clip(1e-8,1-1e-8)
    return -(yes*np.log(p)+(n-yes)*np.log1p(-p))


def conditional_auc(scores,group,positive,negative):
    # Exact weighted comparisons of DISTINCT item IDs. A buyer-item conversion is
    # positive. Each other unconverted buyer-item opportunity supplies the opposing item.
    idx=np.lexsort((scores,group))
    g=group[idx];p=positive[idx].astype(float);q=negative[idx].astype(float);x=scores[idx]
    starts=np.r_[0,np.flatnonzero((g[1:]!=g[:-1])|(x[1:]!=x[:-1]))+1]
    pp=np.add.reduceat(p,starts);qq=np.add.reduceat(q,starts);cell=g[starts]
    groups=np.r_[0,np.flatnonzero(np.diff(cell))+1]
    sizes=np.diff(np.r_[groups,len(pp)])
    prior=np.r_[0.,np.cumsum(qq)[:-1]]
    prior-=np.repeat(prior[groups],sizes)
    self_pairs=p@q
    comparisons=np.add.reduceat(pp,groups)@np.add.reduceat(qq,groups)-self_pairs
    wins=(prior+.5*qq)@pp-.5*self_pairs
    return {'comparisons':int(comparisons),'probability':float(wins/comparisons) if comparisons>0 else None}


def support(a,b,z):
    return {'items':int(z.sum()),'lag_buyers':int(a[z,0].sum()),'lag_eligible':int(a[z,3].sum()),
            'lag_converted':int(a[z,5].sum()),'late_eligible':int(b[z,3].sum()),'late_converted':int(b[z,5].sum()),
            'late_placebo':int(b[z,6].sum()),'late_mutable_true_positive':int(b[z,8].sum()),
            'late_mutable_shuffled_positive':int(b[z,9].sum()),'items_with_lag_mutable_difference':int(((a[:,8]!=a[:,9])&z).sum())}


def block(a,b,cat,group,ps,z):
    if not z.any():
        return {'support':support(a,b,z)}
    r,h=a[z],b[z];g=group[z];p={k:v[z] for k,v in ps.items()}
    pos=h[:,5].astype(float);n=h[:,3].astype(float);neg=n-pos
    scores={k:float(loss(v,pos,n).sum()/n.sum()) for k,v in p.items()}
    paired={k:scores['category_audience_repeats']-scores[k] for k in scores}
    metric={'audience_count':r[:,0],'eligible_count':r[:,3],'prior_any_conversion_count':r[:,7],
            'raw_conversion_count':r[:,5],'raw_shuffled_count':r[:,6],
            'real_rate':r[:,5]/np.maximum(1,r[:,3]),'placebo_rate':r[:,6]/np.maximum(1,r[:,3]),
            'smoothed_real':p['conversion_8'],'smoothed_placebo':p['placebo_8'],
            'real_minus_placebo_smoothed':p['conversion_8']-p['placebo_8']}
    obj={}
    for outcome,k in [('late_real',5),('late_placebo',6)]:
        ys=h[:,k].astype(float)
        obj[outcome]={name:conditional_auc(score,g,ys,n-ys) for name,score in metric.items()}
    # Further condition on the already available unordered high-action count. Cap at
    # eight; the exact-count version on the first eight levels preserves sparse support.
    unordered_groups=np.unique(np.column_stack((g,np.minimum(r[:,7],8))),axis=0,return_inverse=True)[1]
    at_equal_high={k:conditional_auc(metric[k],unordered_groups,pos,neg) for k in
                   ('real_rate','placebo_rate','smoothed_real','smoothed_placebo','real_minus_placebo_smoothed')}
    # Distinguish a repeatable actual-vs-matched-shuffle difference from item appeal
    # retained by the shuffle. Partial out prevalence in the same audience/category cell.
    early_excess=p['conversion_8']-p['placebo_8']
    late_excess=(h[:,5]-h[:,6])/n
    g=np.unique(g,return_inverse=True)[1]
    w=np.bincount(g,weights=n)[g]
    def residual(u):
        return u-np.bincount(g,weights=n*u)[g]/w
    u,v=residual(early_excess),residual(late_excess)
    uv=(n*u)@v
    uu=(n*u)@u;vv=(n*v)@v
    return {'support':support(a,b,z),'logloss_per_late_opportunity':scores,
            'logloss_reduction_vs_popularity':paired,'real_minus_placebo_logloss_reduction':scores['placebo_8']-scores['conversion_8'],
            'conditional_pair':obj,'conditional_pair_also_unordered_high_count_0_to_8plus':at_equal_high,'excess_replication':{'weighted_within_cell_correlation':float(uv/np.sqrt(uu*vv)) if uu*vv>0 else None,
                                                    'slope':float(uv/uu) if uu>0 else None}}


def main():
    t=WORK/'terms.npy';files=WORK/'counts.npy'
    terms=np.load(t,mmap_mode='r');counts=np.load(files,mmap_mode='r')
    assert np.all(np.diff(terms)>0) and counts.shape==(3,2,len(terms),10) and counts.dtype==np.int32
    cat=category_lookup(terms)
    a,b=counts[1,0],counts[2,1]
    checks(a);checks(b)
    valid=cat>=0
    # Exclude conflicting category mappings from both the prior and evaluation.
    a,b,cat,ids=(x[valid] for x in (a,b,cat,terms))
    g=cells(cat,a)
    ps=predictions(a,cat,g)
    common=(a[:,3]>0)&(b[:,3]>0)
    strata={'all_shared_eligible':common,'early_at_least_3':common&(a[:,3]>=3),
            'early_at_least_8':common&(a[:,3]>=8),'early_mutable_difference':common&(a[:,8]!=a[:,9])}
    report={k:block(a,b,cat,g,ps,z) for k,z in strata.items()}
    # Disjoint split by raw ID for a descriptive check. No late label enters any prediction.
    half=((ids.astype('u8')*np.uint64(11400714819323198485))>>np.uint64(63)).astype(bool)
    split={}
    for k,z in [('A',common&~half),('B',common&half)]:
        n=b[z,3];y=b[z,5]
        delta=loss(ps['placebo_8'][z],y,n)-loss(ps['conversion_8'][z],y,n)
        split[k]={'items':int(z.sum()),'late_eligible':int(n.sum()),
                    'logloss_reduction_real_vs_placebo':float(delta.sum()/n.sum()) if n.sum() else None}
    cov={'potential_val_item_ids':len(terms),'excluded_ambiguous_category_item_ids':int((~valid).sum()),
         'lag_cutoff':1789419648,'lag_source_fold':0,'postlag_outcome_fold':1,'lag_item_ids_with_opportunities':int((a[:,3]>0).sum()),
         'postlag_item_ids_with_opportunities':int((b[:,3]>0).sum()),'total_postlag_eligible_buyer_items':int(b[:,3].sum()),
         'total_postlag_actual_converted_buyer_items':int(b[:,5].sum()),
         'eligible_overlap_fraction_of_postlag_opportunities':float(b[common,3].sum()/max(1,b[:,3].sum())),
         'eligible_overlap_fraction_of_postlag_actual_conversions':float(b[common,5].sum()/max(1,b[:,5].sum())),
         'study_periods':'Snapshots separated at the cutoff, not exact action timestamps. Conversion conditional on an observed repeat.',
         'item_category_fields_only':['item_id','category_id'],
         'comparison':'Item ID disjoint from other IDs contributing to its baseline. Global, category, and audience/repeat-cell probabilities from lag fold 0, with fixed strengths 50/32. Item rates shrink with 8 eligible buyers (2/32 sensitivity).',
         'pair_matching':'Same category, log2 past audience and eligible-buyer counts, binned past events per eligible buyer and views per viewer. Distinct item IDs; half credit for equal scores.',
         'input_sha256':{'counts':digest(files),'terms':digest(t)},'strata':report,'item_halves':split}
    (HERE/'replication.json').write_text(json.dumps(cov,indent=2,allow_nan=False)+'\n')
    for key,result in report.items():
        print(key,result['support'],result.get('real_minus_placebo_logloss_reduction'),result.get('excess_replication'),flush=True)

if __name__=='__main__':
    main()
