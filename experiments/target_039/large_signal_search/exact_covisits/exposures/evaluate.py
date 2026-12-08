"""Incremental information in a prior exposure outcome versus seeing that offer at all."""
import json
import numpy as np
import polars as pl
from .data import HERE,WORK,EXACT,SHARED,KEY,ID
from ...cross_category_audience.evaluate import combine
from ...choice_expert.evaluate import FIT_END,TUNE_END,components,ranked_metrics,official_scorer
from ...organic_choices.evaluate import baselines

def main():
    arr=np.fromfile(WORK/'responses.bin','f4').reshape(-1,8)
    prev=np.memmap(EXACT/'scores.bin',mode='r',dtype='f4').reshape(-1,2,7)
    data=pl.read_parquet(SHARED/'query.parquet')
    assert len(arr)==len(prev)==len(data) and (arr[:,1]<=arr[:,0]).all()
    ix=(data['wave']=='v').to_numpy()
    df=data.filter(pl.Series(ix));raw,fit,_,b,receipt=baselines()
    assert df.select(KEY,ID).equals(raw.select(KEY,ID).cast(df.select(KEY,ID).schema))
    y,f,t,i=[raw[k].to_numpy() for k in ['target',KEY,'timestamp',ID]]
    cov=(prev[ix,0,1]>0).astype('f4')
    seen,real,sham,exp,wseen,wreal,wsham,wexp=arr[ix].T
    op=(seen>0).astype('f4')
    # Prior is exact title ID × original position band with shrinkage, calibrated inside donor archive.
    def residual(n,pos,prior):
        return np.arcsinh((pos-prior)/np.sqrt(1+prior))
    arms={'exact':[cov],'exposed':[op],'exact_exposed':[cov,op],
          'real':[cov,op,residual(seen,real,exp)],'sham':[cov,op,residual(seen,sham,exp)],
          'weighted':[cov,op,residual(wseen,wreal,wexp)],'weighted_sham':[cov,op,residual(wseen,wsham,wexp)]}
    sc={'base':b['choice_release']};coeff={}
    for k,signals in arms.items():
        sc[k],coeff[k]=combine(sc['base'].astype(float),signals,y,fit,f)
    judge=official_scorer(); out={}
    for tag,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,yy,ii=f[mask],y[mask],i[mask];s,n=components(ff)
        nd={};top={}
        for k,scores in sc.items():
            nd[k],top[k]=ranked_metrics(scores[mask],ff,ii,yy)
            np.testing.assert_allclose(nd[k].mean(),judge(pl.DataFrame(dict(feed_id=ff,target=yy,score=scores[mask])))['ndcg'],atol=1e-12,rtol=0)
        np.testing.assert_allclose(nd['base'].mean(),receipt['waves'][tag]['metrics']['add_personal_vs_intrinsic']['ndcg'],atol=1e-12,rtol=0)
        def compare(a,b):
            z=nd[a]-nd[b]
            return dict(delta=float(z.mean()),improved=int((z>1e-12).sum()),harmed=int((z< -1e-12).sum()),
                        fixed_top1=int(((yy[top[a]]>0)&(yy[top[b]]==0)).sum()),lost_top1=int(((yy[top[a]]==0)&(yy[top[b]]>0)).sum()))
        rank=np.lexsort((ii,yy,-sc['base'][mask],ff));r=np.empty(len(yy),'i4');r[rank]=np.arange(len(yy))-np.repeat(s,n)+1
        first=np.minimum.reduceat(np.where(yy>0,r,r.max()+1),s)
        out[tag]=dict(feeds=len(s),sample=len(yy),prior_exposure_rows=int(op[mask].sum()),prior_exposure_positives=int(yy[op[mask]>0].sum()),
                      clicked_before_rows=int((real[mask]>0).sum()),clicked_before_positives=int(yy[real[mask]>0].sum()),
                      no_top30=int((first>30).sum()),reachable_top31_exposure=int(((first>30)&np.maximum.reduceat((yy>0)&(op[mask]>0),s)).sum()),
                      reachable_top31_click=int(((first>30)&np.maximum.reduceat((yy>0)&(real[mask]>0),s)).sum()),
                      ndcg={k:float(v.mean()) for k,v in nd.items()},versus_exact={k:compare(k,'exact') for k in arms if k!='exact'},
                      real_vs_sham=compare('real','sham'),real_vs_opportunity=compare('real','exact_exposed'))
    (HERE/'results.json').write_text(json.dumps(dict(fit_feeds=int(np.unique(f[fit]).size),coefs=coeff,waves=out),indent=2)+'\n')
    for w,r in out.items():print(w,r['clicked_before_rows'],r['clicked_before_positives'],r['reachable_top31_click'],r['versus_exact']['real'],r['real_vs_opportunity'],flush=True)
if __name__=='__main__':main()
