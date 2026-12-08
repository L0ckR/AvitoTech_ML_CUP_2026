"""Apply the same early calibration and frozen full-slate metric to both source models."""
import json
import numpy as np
import polars as pl

from ..evaluate import baselines, WORK
from ...choice_expert.evaluate import (KEYS, FIT_END, TUNE_END, BINS, components, calibration, ranked_metrics, transfer, official_scorer)
from experiments.neural_fulltrain_20261117.compare import digest
from pathlib import Path

HERE=Path(__file__).resolve().parent


def main():
    raw,fit,anchor,scores,_=baselines()
    path=WORK/'origin-scores.parquet'
    new=pl.read_parquet(path).sort('feed_id','item_id')
    assert new.select(KEYS).cast(raw.select(KEYS).schema).equals(raw.select(KEYS))
    y,f,item,t=(raw[k].to_numpy() for k in ('target','feed_id','item_id','timestamp'))
    st,sz=components(f); weights={}
    for arm in ('real','shuffled','real_personal','shuffled_personal'):
        score=new[arm].to_numpy()
        assert np.isfinite(score).all()
        scores[arm]=score
        for name,base in [('public',anchor),('choice',scores['choice_release'].astype(float))]:
            tag=name+'_'+arm
            scores[tag],weights[tag]=calibration(base,score,y,f,fit,st,sz)
    out=dict(weights=weights,input_sha256=digest(path),protocol_sha256=digest(HERE/'protocol.md'),
             fit_feeds=len(np.unique(f[fit])),waves={})
    bins=json.loads(BINS.read_text())['bins'];judge=official_scorer()
    for name,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END),('pooled',t>FIT_END)]:
        ff,yy,ii=f[mask],y[mask],item[mask];sizes=components(ff)[1]
        nd,top={},{}
        for k,vals in scores.items():
            nd[k],top[k]=ranked_metrics(vals[mask],ff,ii,yy)
            if name!='pooled':
                official=judge(pl.DataFrame({'feed_id':ff,'target':yy,'score':vals[mask].astype('f4')}))
                np.testing.assert_allclose(nd[k].mean(),official['ndcg'],atol=1e-12,rtol=0)
        def delta(a,b):
            diff=nd[a]-nd[b]
            return dict(delta=float(diff.mean()), public_length_mix=transfer(diff,sizes,bins),
                        top1_fixed=int(((yy[top[a]]>0)&(yy[top[b]]==0)).sum()),
                        top1_lost=int(((yy[top[a]]==0)&(yy[top[b]]>0)).sum()))
        comp={}
        for col,base in [('public','public_predecessor'),('choice','choice_release')]:
            for arm in ('real','real_personal'):
                k=col+'_'+arm
                comp[k+'_vs_base']=delta(k,base)
                comp[k+'_vs_shuffle']=delta(k,k.replace('real','shuffled'))
        out['waves'][name]=dict(feeds=len(sizes),ndcg={k:float(v.mean()) for k,v in nd.items()},contrasts=comp)
        print(name,comp['choice_real_vs_base'],comp['choice_real_vs_shuffle'],flush=True)
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__': main()
