"""Shuffle only the fresh flag among closely matched alternatives for the same buyer."""
import json
import numpy as np
import polars as pl
from .evaluate import arrays
from .release import apply,depths
from .data import HERE,WORK
from ..data import SHARED,KEY,ID
from ...choice_expert.evaluate import FIT_END,TUNE_END,ranked_metrics
from ...organic_choices.evaluate import baselines

def main():
    keys,old,new=arrays('val');raw,fit,_,base,_=baselines()
    cats=pl.read_parquet(SHARED/'query.parquet').filter(pl.col('wave')=='v')
    assert keys.equals(cats.select(KEY,ID).cast(keys.schema))
    x=base['choice_release'];f,i,y,t=[raw[k].to_numpy() for k in [KEY,ID,'target','timestamp']]
    deg=np.diff(np.load(WORK/'val/indptr.npy'))[np.load(WORK/'val/query_item.npy').clip(0)]
    deg=np.where(i>0,deg,0)
    # Official keys have no duplicate item_id. Use inference-only item ID to break baseline ties.
    rank=depths(x,f,i,np.zeros_like(y));cell_rank=np.digitize(rank,[2,6,11,31,61,121])
    w=json.loads((HERE/'results.json').read_text())['weights']['two_weights']
    order_fields=[cell_rank,np.floor(np.log2(1+deg)).astype('i4'),old,cats['category_id'].to_numpy(),f]
    lo=np.lexsort(tuple(order_fields));breaks=np.zeros(len(lo)-1,bool)
    for v in order_fields:breaks|=v[lo][1:]!=v[lo][:-1]
    start=np.r_[0,np.flatnonzero(breaks)+1];n=np.diff(np.r_[start,len(lo)]);yes=np.add.reduceat(new[lo].astype('i4'),start)
    movable=np.empty(len(f),bool);movable[lo]=np.repeat((yes>0)&(yes<n),n)
    target=apply(x,old,new,f,w)
    out={}
    for wave,take in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=f[take],i[take],y[take]
        truth,_=ranked_metrics(target[take],ff,ii,yy)
        out[wave]=dict(mean_real=float(truth.mean()),mutable_rows=int((movable&take).sum()),
                       mutable_positives=int(y[movable&take].sum()),rows=int(take.sum()),real_minus_shuffled=[])
    rng=np.random.default_rng(405783)
    begin=np.repeat(start,n);nn=np.repeat(n,n);within=np.arange(len(lo))-begin
    # Random cyclic shifts, including identity, reproduce the conditional expectation of every row.
    for trial in range(12):
        shift=np.repeat((rng.random(len(n))*n).astype('i4'),n)
        perm=new.copy();perm[lo]=new[lo[begin+(within+shift)%nn]]
        assert new.sum()==perm.sum()
        pred=apply(x,old,perm,f,w)
        for wave,take in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
            dn,_=ranked_metrics(pred[take],f[take],i[take],y[take])
            out[wave]['real_minus_shuffled'].append(float(out[wave]['mean_real']-dn.mean()))
    for v in out.values():v['mean_gain_vs_shuffle']=float(np.mean(v['real_minus_shuffled']))
    (HERE/'conditional-null.json').write_text(json.dumps(out,indent=2)+'\n')
    print([(k,v['mean_gain_vs_shuffle'],v['mutable_rows']) for k,v in out.items()])
if __name__=='__main__':main()
