"""Measure item cohort properties and their transfer to complete candidate lists."""
import json

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from .build import HERE,WORK,load,levels,make
from ..choice_expert.evaluate import FIT_END,TUNE_END,components,ranked_metrics,official_scorer
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import apply, HERE as RELEASE
from ..cross_category_audience.evaluate import combine
from ..organic_choices.evaluate import baselines
from ..market.graph import RAW_VAL


def mapping(query,ids,index):
    place=np.searchsorted(ids,query).clip(0,len(ids)-1)
    hit=ids[place]==query
    ix=np.where(hit,index[place],-1)
    return place,ix,ix>=0


def audit(tables):
    bank=pl.read_parquet('/tmp/avito-market-entry/bank1.parquet')
    bank=bank.sample(n=300_000,seed=43820)
    ids,ix,mask=[bank[k].to_numpy() for k in ['item_id','item_id__embedding_idx','mask']]
    # Each ID has equal weight. The 10 bits indicate days of shows, indexed backwards from source cutoff.
    lut=np.array([sum((9-day)*bool(v&(1<<day)) for day in range(10))/max(v.bit_count(),1) for v in range(1024)])
    last_day_mean=lut[mask]
    val={name:make(ids,ix,name,tables[name])[:,1] for name in tables}
    result={'sample_ids':len(ids),'sources':['embedding table train','anonymous IDs train'],'date_correlations':{}}
    cat=bank['category_id'].to_numpy();n=bank['n'].to_numpy()
    family=np.floor(np.log2(n)).astype('i4')*64+cat
    for name,v in val.items():
        strata=np.bincount(family).clip(1)
        score=v-np.bincount(family,weights=v)[family]/strata[family]
        date=last_day_mean-np.bincount(family,weights=last_day_mean)[family]/strata[family]
        result['date_correlations'][name]=dict(raw_spearman=float(spearmanr(v,last_day_mean).statistic),
            adjusted_pearson=float(np.corrcoef(score,date)[0,1]),days_upper_decile=float(last_day_mean[v>=np.quantile(v,.9)].mean()),
            days_lower_decile=float(last_day_mean[v<=np.quantile(v,.1)].mean()))
    return result


def center_known(x,w,fit):
    z=x.copy()
    z[w]-=z[w&fit].mean(axis=0)
    return z


def user_features(sc,hist,cat,hcat,hh,start,length):
    # Compare supply-age and supply-popularity with what this buyer considered in two history windows.
    out=np.zeros((len(sc),4),dtype='f4')
    for j,(a,n) in enumerate(zip(start,length)):
        qhist=hist[j];kind=hcat[j];mask=hh[j]
        for jcol,hcol in enumerate([0,2]):
            if not np.any(mask):continue
            x=sc[a:a+n,hcol]
            near=np.flatnonzero(mask)[:20]
            overall=qhist[near,jcol].mean()
            out[a:a+n,jcol]=-abs(x-overall)
            for c in np.unique(cat[a:a+n]):
                same=np.flatnonzero(mask&(c==kind))[:20]
                if not len(same):continue
                pick=np.flatnonzero(cat[a:a+n]==c)+a
                out[pick,jcol+2]=-abs(sc[pick,hcol]-qhist[same,jcol].mean())
    return out


def stage(tables,raw,fit):
    fields=['item_id','category_id']
    hist=['history__item_id','history__category_id']
    f=pl.read_parquet(str(RAW_VAL/'impressions/*.parquet'),columns=['feed_id',*fields,*hist]).sort('feed_id')
    rows=f.select('feed_id',*fields).explode(fields).sort('feed_id','item_id')
    assert rows.select('feed_id','item_id').equals(raw.select('feed_id','item_id'))
    histrows=f.select('feed_id',*hist).filter(pl.col(hist[0]).list.len()>0).explode(hist)
    nf=f[hist[0]].list.len().to_numpy()
    assert nf.sum()==len(histrows)
    hcat=np.split(histrows[hist[1]].to_numpy(),np.cumsum(nf)[:-1])
    ref=load('id');index=load('ix')
    ids=rows['item_id'].to_numpy(); cat=rows['category_id'].to_numpy()
    hids=histrows[hist[0]].to_numpy(); r,ix,known=mapping(ids,ref,index);_,hix,hknown=mapping(hids,ref,index)
    ss,n=components(rows['feed_id'].to_numpy())
    original=[]
    for k in ['shows','hist']:
        p=load(k)[:,r].astype(float)
        original.extend([np.log1p(p.sum(0)),(p[1]+1)/(p.sum(0)+2)])
    original=np.where(known[:,None],np.column_stack(original),0).astype('f4')
    flags={'known':known,'cat':cat,'stats':np.column_stack((known,center_known(original,known,fit)))}
    for name in ('observed','control'):
        x=make(ids,ix,name,tables[name])
        z=make(hids,hix,name,tables[name])[:,[0,2]]
        personal=user_features(x,np.split(z,np.cumsum(nf)[:-1]),cat,hcat,np.split(hknown,np.cumsum(nf)[:-1]),ss,n)
        personal[~known]=0
        flags[name]=np.column_stack((center_known(x,known,fit),center_known(personal,known,fit)))
    return flags


def matched_checks(feed,cat,known,y,base,preds):
    start,n=components(feed);pairs=[]
    for a,k in zip(start,n):
        ix=np.arange(a,a+k)
        positives=ix[(y[ix]>0)&known[ix]];neg=ix[(y[ix]==0)&known[ix]]
        choices=[]
        for q in positives:
            ok=neg[cat[neg]==cat[q]]
            if not len(ok):continue
            error=np.abs(base[ok]-base[q]);best=error.argmin()
            if error[best]<=.25:choices.append((error[best],q,ok[best]))
        if choices:pairs.append(min(choices)[1:])
    p,c=np.asarray(pairs).T
    def acc(v):
        return float(np.mean((v[p]>v[c])+.5*(v[p]==v[c])))
    return {'distinct_feeds':len(p),'mean_baseline_logit_gap':float(np.abs(base[p]-base[c]).mean()),
            'accuracy':{name:acc(v) for name,v in preds.items()}}


def main():
    tables={k:levels(k) for k in ['observed','control']}
    result={'cohort_test':audit(tables)}
    raw,fit,_,base,_=baselines()
    key,old,recent=arrays('val')
    assert key.cast(raw.select('feed_id','item_id').schema).equals(raw.select('feed_id','item_id'))
    feed,ids,y,t=[raw[k].to_numpy() for k in ['feed_id','item_id','target','timestamp']]
    w=json.loads((RELEASE/'submission.json').read_text())['calibration']
    base=apply(base['choice_release'],old,recent,feed,w)
    input=stage(tables,raw,fit)
    scores={'incumbent':base};weights={}
    variants={'known_and_exact':input['stats'],'cohort':input['observed'],'anonymous_id':input['control'],
              'exact_and_cohort':np.column_stack((input['stats'],input['observed'])),
              'exact_and_anonymous':np.column_stack((input['stats'],input['control']))}
    for k,X in variants.items():
        scores[k],weights[k]=combine(base.astype(float),list(X.T),y,fit,feed)
    result['weights']=weights
    masks={'early':(t>FIT_END)&(t<=TUNE_END),'late':t>TUNE_END}
    result['waves']={}
    judge=official_scorer()
    for name,mask in masks.items():
        f,i,tgt=feed[mask],ids[mask],y[mask];s,l=components(f);rank={};top={}
        pred={k:v[mask] for k,v in scores.items()}
        for k,v in pred.items():
            rank[k],top[k]=ranked_metrics(v,f,i,tgt)
            value=judge(pl.DataFrame(dict(feed_id=f,score=v,target=tgt)))['ndcg']
            np.testing.assert_allclose(value,rank[k].mean(),atol=1e-12,rtol=0)
        known=input['known'][mask]
        result['waves'][name]=dict(feeds=len(s),covered_candidates=int(known.sum()),covered_positive=int(tgt[known].sum()),positive=int(tgt.sum()),
            matched=matched_checks(f,input['cat'][mask],known,tgt,pred['incumbent'],pred),
            models={k:dict(ndcg=float(q.mean()),delta=float((q-rank['incumbent']).mean()),
                 top_fixed=int(((tgt[top[k]]>0)&(tgt[top['incumbent']]==0)).sum()),top_lost=int(((tgt[top[k]]==0)&(tgt[top['incumbent']]>0)).sum())) for k,q in rank.items()})
    (HERE/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['cohort_test'],result['waves'],flush=True)
if __name__=='__main__':
    main()
