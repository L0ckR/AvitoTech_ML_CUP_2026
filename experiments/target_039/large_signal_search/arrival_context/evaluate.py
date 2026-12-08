import json
import sys
import numpy as np
import polars as pl
from .stage import WORK,HERE
from ..analog_witness.evaluate import flags,frozen
from ..exact_covisits.recent.release import apply,depths
from ..exact_covisits.recent.data import HERE as EXACT
from ..choice_expert.evaluate import FIT_END,TUNE_END,components,ranked_metrics,official_scorer,BINS,transfer
from ..cross_category_audience.evaluate import combine
from ..organic_choices.evaluate import baselines

def signals(arr,missing):
    visits=arr[:,0]
    full,p,f,begin,a=[arr[:,1+5*j:6+5*j] for j in range(5)]
    assert np.array_equal(p[:,0],f[:,0]) and np.array_equal(begin[:,0],a[:,0])
    def rate(x,k):return x[:,k]/np.maximum(x[:,0],1)
    def d(k):return rate(p,k)-rate(f,k)
    def da(k):return rate(begin,k)-rate(a,k)
    return {'before_vs_far':[d(1)*missing],'before_vs_after':[da(1)*missing],
            'before':[rate(full,1)*missing], 'before_all':[rate(full,1)],
            'far':[rate(f,1)*missing],'matched_before':[rate(p,1)*missing],
            'before_after_all':[da(1)],'earlier_profile':[rate(full,k)*missing for k in (1,2,3,4)],
            'earlier_count':[np.log1p(full[:,1])*missing],'strict':[d(3)*missing],
            'degree_only':[np.log1p(visits)*missing],
            'degree_and_before':[np.log1p(visits)*missing,rate(full,1)*missing],
            'degree_and_far':[np.log1p(visits)*missing,rate(f,1)*missing]}

def main(name):
    raw,fit,_,bases,_=baselines()
    f,t,i,y=[raw[k].to_numpy() for k in ['feed_id','timestamp','item_id','target']]
    old,new=flags('val',name)
    base=apply(bases['choice_release'],old,new,f,json.loads((EXACT/'submission.json').read_text())['calibration'])
    arr=np.fromfile(WORK/(name+'-val')/'scores.bin',dtype='f4').reshape(-1,26)
    assert len(arr)==len(y) and np.isfinite(arr).all() and np.max(arr[:,0])<=24
    missing=~(old|new)
    scores={'base':base};weights={}
    if name=='lag':weights=json.loads((HERE/'recent.json').read_text())['weights']
    for k,z in signals(arr,missing).items():
        if name=='lag':scores[k]=frozen(base,z,f,weights[k])
        else:scores[k],weights[k]=combine(base.astype(float),z,y,fit,f)
    bins=json.loads(BINS.read_text())['bins'];judge=official_scorer();out={}
    for w,m in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=f[m],i[m],y[m];st,n=components(ff);nd={};top={}
        for k,x in scores.items():
            nd[k],top[k]=ranked_metrics(x[m],ff,ii,yy)
            np.testing.assert_allclose(judge(pl.DataFrame(dict(feed_id=ff,target=yy,score=x[m])))['ndcg'],nd[k].mean(),atol=1e-12,rtol=0)
        if name=='recent':np.testing.assert_allclose(nd['base'].mean(),json.loads((EXACT/'submission.json').read_text())['waves'][w]['choice_release']['all']['ndcg'],atol=1e-12,rtol=0)
        r=depths(base[m],ff,ii,yy)
        def comp(k,b):
            z=nd[k]-nd[b];rr=depths(scores[k][m],ff,ii,yy)
            return dict(delta=float(z.mean()),weighted=transfer(z,n,bins),short=float(z[n<=50].mean()),long=float(z[n>=120].mean()),
                        first_fixed=int(((yy[top[k]]>0)&(yy[top[b]]==0)).sum()),first_lost=int(((yy[top[k]]==0)&(yy[top[b]]>0)).sum()),
                        from31_to10=int(((yy>0)&(rr<=10)&(r>30)).sum()))
        mm=missing[m];ar=arr[m];hits=mm&(ar[:,2]>0)
        out[w]=dict(feeds=len(n),rows=len(yy),positives=int(yy.sum()),missing=int(mm.sum()),matched_prior=int(hits.sum()),
                    matched_prior_positives=int((hits&(yy>0)).sum()),deep_positive_available=int((hits&(yy>0)&(r>30)).sum()),
                    prior_window=int(((ar[:,1]>0)&mm).sum()),paired_far=int(((ar[:,6]>0)&mm).sum()),paired_next=int(((ar[:,16]>0)&mm).sum()),
                    ndcg=float(nd['base'].mean()),comparisons={k:comp(k,'base') for k in scores if k!='base'},
                    before_minus_far=comp('matched_before','far'),extra_beyond_degree=comp('degree_and_before','degree_only'))
    (HERE/(name+'.json')).write_text(json.dumps(dict(fit_groups=int(np.unique(f[fit]).size),weights=weights,waves=out),indent=2)+'\n')
    for w,z in out.items():print(name,w,z['matched_prior_positives'],{k:round(v['delta'],6) for k,v in z['comparisons'].items()})
if __name__=='__main__':main(sys.argv[1])
