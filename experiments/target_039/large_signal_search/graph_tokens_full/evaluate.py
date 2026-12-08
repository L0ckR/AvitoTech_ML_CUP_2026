"""Frozen two-seed integration, coverage contributions and removal-of-input counterfactual."""
import json
import numpy as np
import polars as pl

from .data import HERE,WORK,FIT_END,TUNE_END,write
from ..choice_expert.evaluate import components,ranked_metrics,official_scorer
from ..exact_covisits.recent.release import depths

SEEDS=(42,666)
NAMES=('zero','real','shuffled','real-flags-removed')

def map_to_archive(new,archive,feed,item):
    src=np.lexsort((item,archive,feed))
    dst=np.lexsort((item,new,feed))
    out=np.empty_like(archive)
    out[dst]=archive[src]
    return out

def integration(base,archives,raw,feed,item):
    maps={s:{name:map_to_archive(values,archives[s],feed,item) for name,values in run.items()} for s,run in raw.items()}
    pred={'incumbent':base}
    for s in maps:
        np.testing.assert_array_equal(map_to_archive(archives[s],archives[s],feed,item),archives[s])
    for use in [*[(s,) for s in maps],tuple(maps)]:
        prefix='both' if len(use)>1 else str(use[0])
        for name in NAMES:
            diff=sum((maps[s][name].astype(float)-maps[s]['zero'])/3 for s in use)
            pred[f'{prefix}_pure_{name}']=(base.astype(float)+diff).astype('f4')
            replacement=sum((maps[s][name].astype(float)-archives[s])/3 for s in use)
            pred[f'{prefix}_replace_{name}']=(base.astype(float)+replacement).astype('f4')
        assert np.array_equal(pred[f'{prefix}_pure_zero'],base)
        diff=sum((maps[s]['real'].astype(float)-maps[s]['real-flags-removed'])/3 for s in use)
        pred[f'{prefix}_same_model_input']=(base.astype(float)+diff).astype('f4')
    return pred

def details(pred,reference,f,it,y,supported):
    starts,lens=components(f)
    n,top=ranked_metrics(pred,f,it,y);old,ot=ranked_metrics(reference,f,it,y)
    total=n-old
    nd=official_scorer()(pl.DataFrame(dict(feed_id=f,target=y,score=pred)))['ndcg']
    np.testing.assert_allclose(nd,n.mean(),atol=1e-12,rtol=0)
    new_rank=depths(pred,f,it,y);old_rank=depths(reference,f,it,y)
    idcg=np.r_[1.,np.cumsum(1/np.log2(2+np.arange(lens.max())))][np.add.reduceat(y.astype(int),starts)]
    rows=y*(1/np.log2(1+new_rank)-1/np.log2(1+old_rank))
    covered=np.add.reduceat(rows*supported,starts)/idcg
    uncovered=np.add.reduceat(rows*~supported,starts)/idcg
    np.testing.assert_allclose(covered+uncovered,total,atol=1e-12,rtol=0)
    # Change only the order between uncovered candidates, keeping their global rank slots fixed.
    nb=np.lexsort((it,y,-reference,f));nn=np.lexsort((it,y,-pred,f))
    before=nb[~supported[nb]];after=nn[~supported[nn]]
    assert np.array_equal(f[before],f[after])
    restricted=old_rank.copy();restricted[after]=old_rank[before]
    internal=np.add.reduceat(y*(1/np.log2(1+restricted)-1/np.log2(1+old_rank)),starts)/idcg
    assert not np.any(restricted[supported]!=old_rank[supported])
    deep=(old_rank>30)&(new_rank<=10)&(y>0)
    lost=(old_rank<=10)&(new_rank>30)&(y>0)
    return dict(ndcg=float(nd),delta=float(total.mean()),feeds=len(n),improved=int((total>1e-12).sum()),worsened=int((total< -1e-12).sum()),
               first_fixed=int(((y[top]>0)&(y[ot]==0)).sum()),first_lost=int(((y[top]==0)&(y[ot]>0)).sum()),
               supported_positive_contribution=float(covered.mean()),unsupported_positive_contribution=float(uncovered.mean()),
               unsupported_only_order_delta=float(internal.mean()),deep_to_top10=int(deep.sum()),top10_to_deep=int(lost.sum()),
               unsupported_deep_to_top10=int((deep&~supported).sum()),unsupported_top10_to_deep=int((lost&~supported).sum()))
def evaluate(z,prefix=""):
    def load_scores(seed,arm):
        tag=prefix if arm!='zero' else ''
        return np.load(WORK/f'{tag}pred-{seed}-{arm}.npy')
    raw={s:{a:load_scores(s,a) for a in NAMES} for s in SEEDS}
    result={}
    for wave,mask in [('early',(z['tt']>FIT_END)&(z['tt']<=TUNE_END)),('late',z['tt']>TUNE_END)]:
        f,i,y,b,g=[z[k][mask] for k in ('feed','it','y','base','actual')]
        arch={s:z['archives'][s][mask] for s in SEEDS}
        rr={s:{a:pred[mask] for a,pred in group.items()} for s,group in raw.items()}
        assert all(np.isfinite(x).all() for run in rr.values() for x in run.values())
        pred=integration(b,arch,rr,f,i)
        waves={k:details(v,b,f,i,y,g>0) for k,v in pred.items()}
        direct={}
        for mode in ['pure','replace']:
            v=pred['both_'+mode+'_real']
            for ref in ['zero','shuffled','real-flags-removed']:
                direct[mode+'_real_to_'+ref]=details(v,pred['both_'+mode+'_'+ref],f,i,y,g>0)
        stand={}
        for s in SEEDS:
            stand[s]={a:float(ranked_metrics(p,f,i,y)[0].mean()) for a,p in rr[s].items()}
            diff=rr[s]['real']-rr[s]['real-flags-removed']
            stand[s]['mean_abs_uncovered_same_model_logit_change']=float(np.abs(diff[g==0]).mean())
        result[wave]=dict(feed_rows=len(y),no_witness_candidates=int((g==0).sum()),no_witness_positives=int(y[g==0].sum()),positives=int(y.sum()),
                          variants=waves,paired=direct,standalone=stand)
    write(HERE/(prefix+'results.json'),result)
    print({w:(v['variants']['both_pure_real']['delta'],v['paired']['pure_real_to_shuffled']['delta']) for w,v in result.items()},flush=True)
