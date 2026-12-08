"""Freeze the transfer weight before measuring both full-slate test windows."""
import json
import numpy as np
import polars as pl
from ..organic_choices.evaluate import baselines
from ..choice_expert.evaluate import (FIT_END,TUNE_END,KEYS,BINS,calibration,components,ranked_metrics,official_scorer,transfer)
from experiments.neural_fulltrain_20261117.compare import digest
from .data import HERE,WORK


def main():
    raw,fit,anchor,scores,_=baselines()
    path=WORK/'scores.parquet'
    pred=pl.read_parquet(path).sort('feed_id','item_id')
    assert pred.select(KEYS).cast(raw.select(KEYS).schema).equals(raw.select(KEYS))
    y,f,item,t=(raw[k].to_numpy() for k in ('target','feed_id','item_id','timestamp'))
    st,sz=components(f); coeff={}
    channels=['real','shuffled','raw','recent_real','recent_raw']
    for arm in channels:
        sig=pred[arm].to_numpy()
        for model,base in [('choice',scores['choice_release']),('public',anchor)]:
            tag=model+'_'+arm
            scores[tag],coeff[tag]=calibration(base.astype(float),sig,y,f,fit,st,sz)
    out={'weights':coeff,'fit':int(len(np.unique(f[fit]))),'scores_sha256':digest(path),'waves':{}}
    judge=official_scorer(); bins=json.loads(BINS.read_text())['bins']
    for wave,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END),('pooled',t>FIT_END)]:
        yy,ff,ii=y[mask],f[mask],item[mask];sizes=components(ff)[1]
        nd={};top={}
        for k,s in scores.items():
            v=s[mask];nd[k],top[k]=ranked_metrics(v,ff,ii,yy)
            if wave!='pooled':
                check=judge(pl.DataFrame({'feed_id':ff,'target':yy,'score':v.astype('f4')}))
                np.testing.assert_allclose(nd[k].mean(),check['ndcg'],atol=1e-12,rtol=0)
        def comp(a,b):
            diff=nd[a]-nd[b]
            return {'delta':float(diff.mean()),'public_length_mix':transfer(diff,sizes,bins),
                    'top1_fixed':int(((yy[top[a]]>0)&(yy[top[b]]==0)).sum()),
                    'top1_lost':int(((yy[top[a]]==0)&(yy[top[b]]>0)).sum())}
        contrasts={}
        for tag,bas in [('choice','choice_release'),('public','public_predecessor')]:
            for arm in channels: contrasts[tag+'_'+arm]=comp(tag+'_'+arm,bas)
            for arm in ('shuffled','raw'): contrasts[tag+'_real_minus_'+arm]=comp(tag+'_real',tag+'_'+arm)
        out['waves'][wave]=dict(feeds=len(sizes),scores={k:float(v.mean()) for k,v in nd.items()},comparisons=contrasts)
        print(wave,contrasts['choice_real'],contrasts['choice_real_minus_shuffled'],flush=True)
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__': main()
