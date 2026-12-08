"""Test the competition-only component of the item-matched models on every official candidate."""
import json
import polars as pl
import numpy as np
from .dataset import HERE,WORK
from .witness import matrices
from ..organic_choices.evaluate import baselines
from ..choice_expert.evaluate import calibration,components,ranked_metrics,official_scorer,FIT_END,TUNE_END,BINS,transfer


def main(exact=False):
    raw,fit,anchor,bases,_=baselines();d=pl.read_parquet(str(WORK/'val/*.parquet')).sort('feed_id','item_id');keys=['feed_id','item_id','target'];assert d.select(keys).cast(raw.select(keys).schema).equals(raw.select(keys));assert 'pos' in d and d['pos'].max()==0
    if exact:
        specialized=pl.read_parquet(WORK/'specific-val.parquet').sort('feed_id','item_id');assert specialized.select(keys).cast(raw.select(keys).schema).equals(raw.select(keys))
    b,c,_=matrices(d);weights=dict(np.load(WORK/'weights.npz'));f,i,y,t=[raw[k].to_numpy() for k in ('feed_id','item_id','target','timestamp')];st,sz=components(f);report={'fit_feeds':int(len(np.unique(f[fit]))),'weights':{},'waves':{}};scores=dict(bases)
    for condition in ('all','later','other_category_later'):
        for arm in ('real','control'):
            w=weights[condition+'_'+arm].mean(0);s=specialized[condition+'_'+arm].to_numpy() if exact else c@w[b.shape[1]:]
            for name,original in [('choice_release',bases['choice_release'].astype(float)),('public_predecessor',anchor)]:
                k='_'.join((name,condition,arm));scores[k],report['weights'][k]=calibration(original,s,y,f,fit,st,sz)
    bins=json.loads(BINS.read_text())['bins'];judge=official_scorer()
    for wave,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        yy,ii,ff=y[mask],i[mask],f[mask];_,sizes=components(ff);fr=pl.DataFrame({'feed_id':ff,'target':yy});nd={};top={}
        for k,value in scores.items():
            nd[k],top[k]=ranked_metrics(value[mask],ff,ii,yy);off=judge(fr.with_columns(pl.Series('score',value[mask].astype('f4'))));np.testing.assert_allclose(nd[k].mean(),off['ndcg'],rtol=0,atol=1e-12)
        data={}
        for condition in ('all','later','other_category_later'):
            for name in bases:
                k='_'.join((name,condition,'real'));ctrl='_'.join((name,condition,'control'));dif=nd[k]-nd[name];dt=nd[k]-nd[ctrl]
                data[name+'_'+condition]=dict(ndcg=float(nd[k].mean()),vs_base=float(dif.mean()),vs_control=float(dt.mean()),vs_base_public_mix=transfer(dif,sizes,bins),top1_fixed=int(((yy[top[k]]>0)&(yy[top[name]]==0)).sum()),top1_lost=int(((yy[top[k]]==0)&(yy[top[name]]>0)).sum()))
        report['waves'][wave]=dict(feeds=len(sizes),candidates=len(yy),results=data)
    (HERE/('swapped-ids-ndcg.json' if exact else 'ndcg.json')).write_text(json.dumps(report,indent=2)+'\n');print([(w,r['results']['choice_release_all']) for w,r in report['waves'].items()])

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--exact',action='store_true');main(parser.parse_args().exact)
