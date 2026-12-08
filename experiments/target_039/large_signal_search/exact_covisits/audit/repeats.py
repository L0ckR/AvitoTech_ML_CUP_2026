"""Attribute binary flag gain to a candidate previously present or absent from its buyer's actual history."""
import json
import numpy as np
import polars as pl
from ..data import WORK,SHARED,VFILES
from ...organic_choices.evaluate import baselines
from ...choice_expert.evaluate import FIT_END,TUNE_END,BINS
from .replay import HERE,groups,gains,public_weight

def main():
    r,_,_,s,_=baselines();f,i,y,t=[r[v].to_numpy() for v in ['feed_id','item_id','target','timestamp']]
    h=pl.read_parquet(VFILES,columns=['feed_id','history__item_id']).sort('feed_id');st,sz=groups(f);np.testing.assert_array_equal(h['feed_id'],f[st]);repeat=np.zeros(len(r),bool)
    for (feed,history),p,n in zip(h.iter_rows(),st,sz):
        repeat[p:p+n]=np.isin(i[p:p+n],np.asarray(history,'i4'))
    src=pl.read_parquet(SHARED/'query.parquet',columns=['feed_id','wave','item_id']);ok=(src['wave']=='v').to_numpy()
    sbin=np.memmap(WORK/'scores.bin',mode='r',dtype='f4',shape=(len(src),2,7))[ok,0,1]>0
    q=json.loads((HERE.parent/'results.json').read_text())['coefficients']['any_witness']; base=s['choice_release'];bins=json.loads(BINS.read_text())['bins'];output={}
    for w,k in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy,rep,xx,b=[v[k] for v in [f,i,y,repeat,sbin,base]];g,n=groups(ff);cen=xx-np.repeat(np.add.reduceat(xx.astype(float),g)/n,n);z=(q['base']*b.astype(float)+q['expert']*cen/q['scale']).astype('f4')
        old,_,a=gains(b,ff,yy,ii);new,_,c=gains(z,ff,yy,ii);out={}
        for name,v in [('seen',rep),('novel',~rep)]:
            d=np.add.reduceat((c-a)*v,g)
            out[name]=dict(candidates=int(v.sum()),positives=int(yy[v].sum()),covered=int((xx&v).sum()),covered_positives=int((xx&v&(yy>0)).sum()),raw_ndcg_contribution=float(d.mean()),public_mix_contribution=float(public_weight(d,n,bins)))
        output[w]=out
    (HERE/'repeat.json').write_text(json.dumps(output,indent=2)+'\n');print(output,flush=True)

if __name__=='__main__':main()
