"""Calibrate event labels on shown items, sampling eligible buyers before alignment and outcome selection."""
import argparse
from collections import Counter
import json
import numpy as np
import polars as pl

from .audit import H,HERE,CUT,EXISTING,WORK,RAW_VAL


def main(pilot,sample):
    files=sorted(json.loads((EXISTING if pilot else WORK/'inventory.json').read_text()).values());rng=np.random.default_rng(488117)
    val=pl.scan_parquet(str(RAW_VAL/'impressions/*.parquet')).select('user_id').unique().collect()['user_id'];m=(pl.scan_parquet(files).select('user_id','timestamp','feed_id').filter((pl.col('user_id')>0)&~pl.col('user_id').is_in(val.implode())).collect().sort('user_id','timestamp','feed_id'))
    u,t,f=[m[k].to_numpy() for k in ('user_id','timestamp','feed_id')]; unique=np.r_[True,(u[:-1]!=u[1:])|(t[:-1]!=t[1:])]&np.r_[(u[:-1]!=u[1:])|(t[:-1]!=t[1:]),True];gap=t[1:]-t[:-1]
    cand=np.flatnonzero((u[1:]==u[:-1])&unique[1:]&unique[:-1]&(gap>0)&(gap<=72*3600)&((t[1:]<CUT)==(t[:-1]<CUT)))
    order=cand[np.lexsort((t[cand],gap[cand],u[cand]))];order=order[np.r_[True,u[order[1:]]!=u[order[:-1]]]];chosen=rng.choice(order,min(len(order),sample),replace=False)
    ids=pl.Series(np.r_[f[chosen],f[chosen+1]])
    rows=(pl.scan_parquet(files).select('feed_id','item_id','target',H[0],H[3],H[4]).filter(pl.col('feed_id').is_in(ids.implode())).collect());byfeed={r['feed_id']:r for r in rows.iter_rows(named=True)};res={}
    for period,sel in [('early',chosen[t[chosen]<CUT]),('late',chosen[t[chosen]>=CUT]),('all',chosen)]:
        co=Counter()
        for j in sel:
            a=byfeed[f[j]];b=byfeed[f[j+1]];old=list(zip(a[H[0]],a[H[3]],a[H[4]],strict=True));new=list(zip(b[H[0]],b[H[3]],b[H[4]],strict=True));key=old[:8]
            if len(key)!=8 or len({v[0] for v in key if v[0]>0})<3:continue
            hits=[k for k in range(len(new)-7) if new[k:k+8]==key]
            if len(hits)!=1:continue
            co['aligned']+=1;co['nonempty_prefix']+=hits[0]>0;ev={}
            for it,kind,src in reversed(new[:hits[0]]):
                if it>0 and it not in ev:ev[it]=(kind,src)
            y={}
            for it,label in zip(a['item_id'],a['target']):
                if it>0:y[it]=max(label,y.get(it,0))
            for it,yi in y.items():
                hit=(ev.get(it)==(1,1));co['shown']+=1;co['actual_positive']+=yi;co['proxy_positive']+=hit;co['both']+=hit*yi;co['any_observed']+=it in ev;co['any_both']+=((it in ev)*yi)
        res[period]=dict(buyers_sampled_before_outcomes=len(sel),**dict(co),ppv=co['both']/co['proxy_positive'],recall=co['both']/co['actual_positive'],any_ppv=co['any_both']/co['any_observed'],any_recall=co['any_both']/co['actual_positive'])
    (HERE/f'proxy-{len(files)}.json').write_text(json.dumps({'eligible_buyers':len(order),'waves':res},indent=2)+'\n');print(res)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pilot128',action='store_true');p.add_argument('--sample',type=int,default=4000);a=p.parse_args();main(a.pilot128,a.sample)
