"""Length transport, top of slate and depth movement of the two-seed replacement."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from .data import val,WORK,HERE,FIT_END,TUNE_END,write
from .evaluate import NAMES,SEEDS,integration
from ..choice_expert.evaluate import ranked_metrics,components,BINS
from ..exact_covisits.recent.release import depths

def main():
    z=val()
    bins=json.loads(BINS.read_text())['bins']
    test_root='/tmp/avito-ml-cup-2026/neural-raw/test/impressions/*.parquet'
    test_lengths=pl.scan_parquet(test_root).select(pl.col('item_id').list.len().alias('n')).collect()['n'].to_numpy()
    assert len(test_lengths)==28_595
    for row in bins:
        row['test_weight']=float(((test_lengths>=row['lo'])&(test_lengths<=row['hi'])).mean())
    assert abs(sum(row['test_weight'] for row in bins)-1)<1e-12
    out={}
    for w,mask in [('early',(z['tt']>FIT_END)&(z['tt']<=TUNE_END)),('late',z['tt']>TUNE_END),('pooled',z['tt']>FIT_END)]:
        f,i,y,b,g=[z[k][mask] for k in ['feed','it','y','base','actual']]
        starts,n=components(f)
        rr={s:{} for s in SEEDS}
        for s in SEEDS:
            for a in NAMES:
                tag='gain-' if a!='zero' else ''
                rr[s][a]=np.load(WORK/f'{tag}pred-{s}-{a}.npy')[mask]
        pred=integration(b,{s:z['archives'][s][mask] for s in SEEDS},rr,f,i)
        allscores={'incumbent':b}
        for a in NAMES:
            allscores[a]=pred['both_replace_'+a]
        nd={};top={};rank={}
        for k,v in allscores.items():
            nd[k],top[k]=ranked_metrics(v,f,i,y)
            rank[k]=depths(v,f,i,y)
        report={}
        for model,baseline in [('real','incumbent'),('zero','incumbent'),('shuffled','incumbent'),('real','zero'),('real','shuffled'),('real','real-flags-removed')]:
            d=nd[model]-nd[baseline];dr=rank[baseline];nr=rank[model];f0=y[top[baseline]];f1=y[top[model]]
            result={}
            for name,sel in [('all',n>0),('short',n<=50),('medium',(n>=51)&(n<=119)),('long',n>=120)]:
                rm=np.repeat(sel,n);pos=(y==1)&rm;deep=pos&(dr>30);mm={}
                for cut in [10,30]:
                    promote=deep&(nr<=cut);lost=pos&(dr<=cut)&(nr>30)
                    mm[f'deep_to_{cut}']=int(promote.sum());mm[f'{cut}_to_deep']=int(lost.sum())
                result[name]=dict(feeds=int(sel.sum()),delta=float(d[sel].mean()),raw_contribution=float(np.sum(d[sel])/len(d)),
                                  first_fixed=int((sel&(f1>0)&(f0==0)).sum()),first_lost=int((sel&(f1==0)&(f0>0)).sum()),**mm,
                                  deep_positives=int(deep.sum()),sum_positive_places_recovered_above_30=int(np.maximum(dr[deep]-nr[deep],0).sum()))
            for kind in ['test','public']:
                weighted=0.;long=0.
                for row in bins:
                    m=(n>=row['lo'])&(n<=row['hi']);assert m.any()
                    prog=float(d[m].mean())*row[kind+'_weight'];weighted+=prog
                    if row['lo']>=120:long+=prog
                result[kind+'_weights']={'delta':weighted,'long_contribution':long}
            report[model+'_vs_'+baseline]=result
        out[w]=report
    write(HERE/'gain-segments.json',out)
    print({w:{k:(v['public_weights']['delta'],v['test_weights']['delta']) for k,v in x.items()} for w,x in out.items()},flush=True)
if __name__=='__main__':main()
