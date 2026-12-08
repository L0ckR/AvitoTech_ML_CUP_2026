"""Official-menu reach of a targeted pairwise model for close, actually displayed alternatives."""
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import linear_sum_assignment

from .....position_permutation.refit import train as native
from ....production_budget_audit.evaluation.score import inputs, assess, components, official_scorer

HERE=Path(__file__).resolve().parent


def best_swaps(sim, positives, negatives, ranks, score_target):
    # Each positive may exchange its slot with one directly eligible negative.
    # Dummy columns allow every positive to decline a swap. Another eligible
    # edge can never reuse either item in a single matched permutation.
    discount=1/np.log2(1+ranks)
    gain=discount[negatives][None,:]-discount[positives][:,None]
    matrix=np.where(sim,gain,-2.)
    matrix=np.column_stack([matrix,np.zeros((len(positives),len(positives)))])
    aa,bb=linear_sum_assignment(matrix,maximize=True)
    ok=(bb<len(negatives))&(matrix[aa,bb]>0)
    p=positives[aa[ok]]
    n=negatives[bb[ok]]
    new=ranks.copy()
    new[p]=ranks[n]
    new[n]=ranks[p]
    assert len(set(new))==len(new)
    idcg=np.sum(1/np.log2(2+np.arange(len(positives))))
    total=float(matrix[aa[ok],bb[ok]].sum()/idcg)
    replay=float(np.dot(score_target,1/np.log2(1+new)-discount)/idcg)
    np.testing.assert_allclose(total,replay,atol=3e-15)
    return total, int((new[p]==1).sum()), len(p), int(np.sum((ranks[p]>30)&(new[p]<=10)))


def main():
    f,i,y,b,_,waves=inputs()
    data,_=native.prepare_validation(native.load_state(666))
    keys=data.keys.with_row_index('raw').sort('feed_id','item_id')
    np.testing.assert_array_equal(keys['feed_id'],f)
    np.testing.assert_array_equal(keys['item_id'],i)
    raw=keys['raw'].to_numpy()
    vec=data.items.numpy()
    cat=data.category.numpy()[raw]
    hvec=data.history_items.numpy()
    # A same-category buyer history is not required for the pair oracle.
    roster={int(fid):j for j,fid in enumerate(data.feeds['feed_id'])}
    st,n=components(f)
    rank=assess(b,f,i,y)['rank']
    thresholds=(.85,.90,.95)
    result={}
    for phase in ('early','late'):
        select=waves[phase][st]
        stats={str(t):dict(available_positives=0,covered_feeds=0,eligible_edges=0,total_positives=0,swaps=0,fixed_top1=0,deep_to_top10=0,
                           ndcg_sum=0.,base_pair_wins=0.,prefix_pair_wins=0.,equal_base_prefix=0,correct_when_disagree=0.,disagree=0,
                           dyad_feeds=0,hist_pairs=0) for t in thresholds}
        for a,size in zip(st[select],n[select]):
            sl=slice(a,a+size)
            label=y[sl]
            pos=np.flatnonzero(label>0);neg=np.flatnonzero(label==0)
            if not len(neg) or not len(pos):continue
            v=vec[raw[sl]].astype('f4')
            v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)
            cos=v[pos]@v[neg].T
            compatible=(cos>0)&(cat[sl][pos,None]==cat[sl][neg])&(cat[sl][pos,None]>0)
            j=roster[int(f[a])]
            h0=data.history_offsets[j];h1=min(h0+16,data.history_offsets[j+1])
            h=hvec[h0:h1].astype('f4')
            hn=np.linalg.norm(h,axis=1)
            h=h[hn>0]/hn[hn>0,None]
            pref=(v@h.T).max(1) if len(h) else None
            for threshold in thresholds:
                s=stats[str(threshold)]
                eligible=compatible&(cos>=threshold)
                eligible&=(eligible.sum(1)>=3)[:,None]
                coverage=eligible.any(1)
                s['total_positives']+=len(pos)
                s['available_positives']+=int(coverage.sum())
                s['covered_feeds']+=int(coverage.any())
                s['eligible_edges']+=int(eligible.sum())
                if not coverage.any():continue
                value,first,swaps,deep=best_swaps(eligible,pos,neg,rank[sl],label.astype(int))
                s['ndcg_sum']+=value;s['fixed_top1']+=first;s['swaps']+=swaps;s['deep_to_top10']+=deep
                # One label-conditioned comparison per feed, nearest in incumbent score.
                # ID resolves ties deterministically. It is a diagnostic, not inference.
                l,r=np.nonzero(eligible)
                p0,n0=pos[l],neg[r]
                best=np.lexsort((i[a+n0],i[a+p0],abs(b[a+p0]-b[a+n0])))[0]
                pp,nn=p0[best],n0[best]
                vw=float((1+np.sign(b[a+pp]-b[a+nn]))/2)
                s['base_pair_wins']+=vw;s['dyad_feeds']+=1
                if pref is not None:
                    vh=float((1+np.sign(pref[pp]-pref[nn]))/2)
                    s['hist_pairs']+=1;s['prefix_pair_wins']+=vh
                    if vh!=vw:
                        s['disagree']+=1;s['correct_when_disagree']+=vh
        for s in stats.values():
            s['oracle_full_ndcg_delta']=s.pop('ndcg_sum')/int(select.sum())
            s['base_nearest_pair_accuracy']=s['base_pair_wins']/max(s['dyad_feeds'],1)
            s['prefix_nearest_pair_accuracy']=s['prefix_pair_wins']/max(s['hist_pairs'],1)
            s['prefix_accuracy_on_disagreement']=s['correct_when_disagree']/max(s['disagree'],1)
            s.pop('equal_base_prefix')
            s['feeds']=int(select.sum())
        result[phase]=stats
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print({w:{t:(s['available_positives'],s['oracle_full_ndcg_delta']) for t,s in d.items()} for w,d in result.items()})


if __name__=='__main__':main()
