"""Separate stale and recently observed buyer histories without using the held-out targets for fitting."""
import json
import numpy as np
import polars as pl
from .data import HERE,WORK
from ..release.features import OUT,KEY,ID
from ..release.segments import predict
from ..release.submit import HERE as RELEASE
from ...organic_choices.evaluate import baselines
from ...choice_expert.evaluate import FIT_END,TUNE_END,BINS,transfer,components,ranked_metrics,official_scorer
from ...cross_category_audience.evaluate import combine

def arrays(split):
    old=pl.read_parquet(OUT[split]/'witness.parquet')
    new=pl.read_parquet(WORK/split/'witness.parquet')
    assert old.select(KEY,ID).equals(new.select(KEY,ID)) and not new['recent'].null_count()
    return old.select(KEY,ID),old['any_witness'].to_numpy(),new['recent'].to_numpy()

def main():
    keys,old,recent=arrays('val');raw,fit,_,base,_=baselines()
    assert keys.cast(raw.select(KEY,ID).schema).equals(raw.select(KEY,ID))
    f,t,i,y=[raw[k].to_numpy() for k in [KEY,'timestamp',ID,'target']]
    prior=json.loads((RELEASE.parent/'audit/segment.json').read_text())['variants']['archived_choice_release']
    ranges=prior['passed'];coef=prior['first_half_bonus'];b=base['choice_release']
    sc={'base':b};weights={}
    for k,flag in [('old',old),('recent',recent),('union',old|recent),('both',old&recent)]:
        sc[k],_=predict(b,flag,f,ranges,coef)
        sc[k+'_all'],_=predict(b,flag,f,[[1,10000]],coef)
    # Two binary flags learn separate weights, preserving buyer deduplication in the alternative union.
    sc['two_weights'],weights['two_weights']=combine(b.astype(float),[old,recent],y,fit,f)
    w_public=json.loads(BINS.read_text())['bins'];judge=official_scorer();out={}
    for wave,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=f[mask],i[mask],y[mask];s,n=components(ff);nd={};tp={}
        for k,score in sc.items():
            pred=score[mask]
            nd[k],tp[k]=ranked_metrics(pred,ff,ii,yy)
            np.testing.assert_allclose(judge(pl.DataFrame(dict(feed_id=ff,target=yy,score=pred)))['ndcg'],nd[k].mean(),atol=1e-12,rtol=0)
        np.testing.assert_allclose((nd['old']-nd['base']).mean(),prior['applied'][wave]['raw'],atol=1e-12)
        r=np.lexsort((ii,yy,-sc['base'][mask],ff));rank=np.empty(len(yy),'i4')
        rank[r]=np.arange(len(r))-np.repeat(s,n)+1
        first=np.minimum.reduceat(np.where(yy>0,rank,rank.max()+1),s)
        def compare(k,a):
            d=nd[k]-nd[a];return dict(ndcg=float(nd[k].mean()),delta=float(d.mean()),weighted_public=transfer(d,n,w_public),
              short=float(d[n<=50].mean()),mid=float(d[(n>50)&(n<120)].mean()),long=float(d[n>=120].mean()),
              first_fixed=int(((yy[tp[k]]>0)&(yy[tp[a]]==0)).sum()),first_lost=int(((yy[tp[k]]==0)&(yy[tp[a]]>0)).sum()))
        coverage={}
        for k,hits in [('old',old),('recent',recent),('union',old|recent),('incremental',~old&recent)]:
            h=hits[mask];hit=(yy>0)&h
            coverage[k]=dict(candidates=int(h.sum()),positives=int(hit.sum()),deep=int((hit&(rank>30)).sum()),
                             recoverable_no_top_30=int(((first>30)&np.maximum.reduceat(hit,s)).sum()))
        out[wave]=dict(feeds=len(s),eligible_empty_top30=int((first>30).sum()),coverage=coverage,
                       versus_base={k:compare(k,'base') for k in sc if k!='base'},
                       versus_old={k:compare(k,'old') for k in ['recent','union','both','two_weights']},
                       versus_old_all={k:compare(k,'old_all') for k in ['recent_all','union_all','both_all','two_weights']})
    keys,ot,nt=arrays('test');ts=keys.with_columns(pl.Series('old',ot),pl.Series('recent',nt))
    allres=dict(weights=weights,frozen_coef=coef,waves=out,test={'old':int(ot.sum()),'recent_only':int((nt&~ot).sum()),'union':int((ot|nt).sum())})
    (HERE/'results.json').write_text(json.dumps(allres,indent=2)+'\n')
    for w,v in out.items():print(w,v['coverage'],{k:x['delta'] for k,x in v['versus_old'].items()},flush=True)
if __name__=='__main__':main()
