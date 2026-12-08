"""Estimate the two new binary bonuses on old OOF only and evaluate fixed official slates."""
import json
import numpy as np
import polars as pl
from .data import HERE,WORK
from ..recent.evaluate import arrays
from ..recent.release import apply
from ...organic_choices.evaluate import baselines
from ...cross_category_audience.evaluate import combine
from ...choice_expert.evaluate import FIT_END,TUNE_END,BINS,components,official_scorer,transfer
from ..audit.replay import gains

def main():
    rr,fit,_,archive,_=baselines();ff,ii,yy,tt=[rr[n].to_numpy() for n in ('feed_id','item_id','target','timestamp')]
    keys,old,recent=arrays('val');d=pl.read_parquet(WORK/'val/features.parquet')
    assert keys.equals(rr.select('feed_id','item_id').cast(keys.schema)) and keys.equals(d.select('feed_id','item_id'))
    receipt=json.loads((HERE.parent/'recent/submission.json').read_text())
    base=apply(archive['choice_release'],old,recent,ff,receipt['calibration'])
    v={k:d[k].to_numpy() for k in ['direct_new','cross_only','fake_cross']}
    out={'base':base};weights={};halves={};combos={'both':['direct_new','cross_only'],'direct_only':['direct_new'],'cross_only':['cross_only'],'fake_added':['direct_new','fake_cross']}
    st,sz=components(ff);median=np.median(tt[st][fit[st]])
    for name,terms in combos.items():
        out[name],weights[name]=combine(base.astype(float),[v[k] for k in terms],yy,fit,ff)
    for name,mask in [('older_oof',fit&(tt<=median)),('newer_oof',fit&(tt>median))]:
        out[name],halves[name]=combine(base.astype(float),[v[k] for k in combos['both']],yy,mask,ff)
    judge=official_scorer();bins=json.loads(BINS.read_text())['bins'];waves={}
    for group,mask in [('oof',fit),('early',(tt>FIT_END)&(tt<=TUNE_END)),('late',tt>TUNE_END)]:
        f,i,y=ff[mask],ii[mask],yy[mask];s,n=components(f);z0=base[mask];r0,n0,_=gains(z0,f,y,i)
        if group!='oof':
            np.testing.assert_allclose(n0.mean(),receipt['waves'][group]['choice_release']['all']['ndcg'],atol=1e-12,rtol=0)
        prev=np.maximum.reduceat((r0==1)&(y>0),s);stats={};support={}
        for name,p in out.items():
            z=p[mask];rank,nd,_=gains(z,f,y,i);up=nd-n0;now=np.maximum.reduceat((rank==1)&(y>0),s)
            if group!='oof':np.testing.assert_allclose(judge(pl.DataFrame(dict(feed_id=f,target=y,score=z)))['ndcg'],nd.mean(),atol=1e-12,rtol=0)
            stats[name]=dict(ndcg=float(nd.mean()),delta=float(up.mean()),length_weighted=float(transfer(up,n,bins)),improved=int(np.sum(up>1e-12)),
                              harmed=int(np.sum(up< -1e-12)),first_fixed=int(np.sum(now&~prev)),first_lost=int(np.sum(prev&~now)),
                              deep_to_top10=int(np.sum((r0>30)&(rank<=10)&(y>0))),deep_to_top30=int(np.sum((r0>30)&(rank<=30)&(y>0))))
        for name,flag in v.items():
            x=flag[mask];hit=x&(y>0);depths=np.bincount(np.digitize(r0[hit],[2,6,11,31]),minlength=5)
            # Optimistically push only marked positive candidates to the top, preserving all other relative positions.
            ceiling=z0.astype(float)+(z0.max()-z0.min()+1)*hit
            _,oo,_=gains(ceiling,f,y,i)
            support[name]=dict(rows=int(x.sum()),feeds=int(np.maximum.reduceat(x,s).sum()),positives=int(hit.sum()),
                positive_depth_1_2to5_6to10_11to30_31plus=depths.tolist(),oracle_promotion_only=float((oo-n0).mean()))
        waves[group]=dict(feeds=len(n),support=support,metrics=stats)
    result=dict(arms=combos,weights=weights,half_weights=halves,waves=waves)
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print({w:{k:round(z['delta'],8) for k,z in a['metrics'].items()} for w,a in waves.items()},flush=True)

if __name__=='__main__':main()
