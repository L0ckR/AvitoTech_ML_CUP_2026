"""Evaluate all slates under full NDCG; keep a paired evaluation of matched source choices."""
import json
import numpy as np
import polars as pl
from scipy.optimize import minimize

from .scores import FNAME
from .stage import HERE,WORK
from ..exact_covisits.data import SHARED,WORK as EXACT,FILES,KEY,ID
from ..choice_expert.evaluate import FIT_END,TUNE_END,BINS,components,ranked_metrics,calibration,centered,official_scorer,transfer
from ..organic_choices.evaluate import baselines

def combine(base,extra,labels,fit,feed):
    starts,size=components(feed)
    inputs=np.column_stack([centered(e.astype(float),starts,size) for e in extra])
    scale=inputs[fit].std(axis=0).clip(1e-4)
    x=np.column_stack((base,inputs/scale))
    xx=x[fit];y=labels[fit].astype(float)
    s,n=components(feed[fit]);y/=np.repeat(np.add.reduceat(y,s).clip(1),n)
    def obj(coeff):
        v=xx@coeff
        ex=np.exp(v-np.repeat(np.maximum.reduceat(v,s),n))
        p=ex/np.repeat(np.add.reduceat(ex,s),n)
        return -(y@np.log(p.clip(1e-100)))/len(n)+.005*sum(coeff[1:]**2),xx.T@(p-y)/len(n)+.01*np.r_[0.,coeff[1:]]
    res=minimize(obj,np.r_[1.,np.zeros(len(extra))],jac=True,method='L-BFGS-B',bounds=[(.05,8.)]+[(-8.,8.)]*len(extra))
    assert res.success
    return (x@res.x).astype('f4'),dict(scale=scale.tolist(),coef=res.x.tolist())

def source_check(frame,data):
    ids=frame[KEY].unique().implode();cols=[ID,'pos','target','category_id']
    pos=(pl.scan_parquet(FILES).select(KEY,*cols).filter(pl.col(KEY).is_in(ids)).explode(*cols)
         .group_by(KEY,ID,'target','category_id').agg(pl.col('pos').min()).collect())
    x=frame.with_row_index('seq').join(pos,on=[KEY,ID,'target','category_id'],how='left',validate='m:1').sort('seq')
    assert not x['pos'].null_count()
    p,y,c,ii,f=[x[k].to_numpy() for k in ['pos','target','category_id',ID,KEY]]
    d=np.log1p(data[:,-1]);a,n=components(f);pairs=[]
    for j,k in zip(a,n):
        idx=np.arange(j,j+k); best=None
        neg=idx[y[idx]==0]
        for i in idx[y[idx]==1]:
            opts=neg[(ii[neg]!=ii[i])&(c[neg]==c[i])&(abs(p[neg]-p[i])<=5)]
            if not len(opts):continue
            z=opts[np.lexsort((ii[opts],abs(d[opts]-d[i]),abs(p[opts]-p[i])))[0]]
            key=(abs(int(p[z])-int(p[i])),abs(d[z]-d[i]),int(ii[z]),i,z)
            if best is None or key<best:best=key
        if best:pairs.append(best[-2:])
    l,r=np.asarray(pairs).T;out={}
    for tag,ok in [('all',np.ones(len(l),bool)),('both_have_cross_category_history',(data[l,6]>0)&(data[r,6]>0))]:
        u,v=l[ok],r[ok]
        out[tag]={'pairs':len(u),'accuracy':{item:float(np.mean((data[u,j]>data[v,j])+.5*(data[u,j]==data[v,j]))) for j,item in enumerate(FNAME[:-1])}}
    return out

def main():
    frame=pl.read_parquet(SHARED/'query.parquet')
    prod=(frame['wave']=='h').to_numpy()
    extra=np.load(WORK/'scores.npy')
    cov=np.memmap(EXACT/'scores.bin',dtype='f4',mode='r').reshape(-1,2,7)
    pairs=source_check(frame.filter(pl.Series(prod)),np.column_stack((extra[prod],cov[prod,0,0])))
    raw,fit,_,saved,receipt=baselines()
    assert raw.select(KEY,ID).equals(frame.filter(pl.Series(~prod)).select(KEY,ID).cast(raw.select(KEY,ID).schema))
    f,i,y,t=[raw[k].to_numpy() for k in (KEY,ID,'target','timestamp')]
    b=saved['choice_release']
    st,sz=components(f)
    x={key:extra[~prod,j] for j,key in enumerate(FNAME)}
    hit=(cov[~prod,0,1]>0).astype('f4')
    variants={'exact':[hit],**{k:[x[k]] for k in FNAME[:-1]},
              'exact_and_cross':[hit,x['cross']],'exact_and_within':[hit,x['within']],
              'exact_and_both':[hit,x['cross'],x['within']],
              'exact_and_swapped_buyer':[hit,x['swapped_buyer']],
              'exact_and_swapped_item':[hit,x['swapped_item']]}
    sc={'base':b};coef={}
    for k,inputs in variants.items():
        sc[k],coef[k]=combine(b.astype(float),inputs,y,fit,f)
    ev,check=calibration(b.astype(float),hit,y,f,fit,st,sz)
    np.testing.assert_allclose(sc['exact'],ev,atol=1e-6,rtol=0)
    weights=json.loads(BINS.read_text())['bins']
    judge=official_scorer(); out={}
    for wave,ok in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=f[ok],i[ok],y[ok]
        st,sz=components(ff);metric={};top={};order={}
        for k,score in sc.items():
            v=score[ok];metric[k],top[k]=ranked_metrics(v,ff,ii,yy)
            order[k]=np.lexsort((ii,yy,-v,ff))
            np.testing.assert_allclose(metric[k].mean(),judge(pl.DataFrame(dict(feed_id=ff,target=yy,score=v)))['ndcg'],atol=1e-12,rtol=0)
        np.testing.assert_allclose(metric['base'].mean(),receipt['waves'][wave]['metrics']['add_personal_vs_intrinsic']['ndcg'],atol=1e-12,rtol=0)
        def ranks(o):
            r=np.empty(len(o),'i4');r[o]=np.arange(len(o))-np.repeat(st,sz)+1;return r
        rb=ranks(order['base']);deep=(yy>0)&(rb>30)
        def comp(k,ref):
            z=metric[k]-metric[ref];rk=ranks(order[k]);rr=ranks(order[ref])
            return dict(delta=float(z.mean()),by_public_lengths=transfer(z,sz,weights),ndcg=float(metric[k].mean()),
                        first_fixed=int(((yy[top[k]]>0)&(yy[top[ref]]==0)).sum()),first_lost=int(((yy[top[k]]==0)&(yy[top[ref]]>0)).sum()),
                        rescued31_to10=int(((rk<=10)&deep).sum()),lost_top10_to31=int(((rk>30)&(rb<=10)&(yy>0)).sum()),
                        positive_into_top10=int(((rk<=10)&(rr>10)&(yy>0)).sum()),positive_out_of_top10=int(((rk>10)&(rr<=10)&(yy>0)).sum()))
        out[wave]={'feeds':len(sz),'rows':len(ff),'cross_support':int((x['cross_mass'][ok]>1e-4).sum()),
                   'cross_positive_support':int(((x['cross_mass'][ok]>1e-4)&(yy>0)).sum()),'deep':int(deep.sum()),
                   'baseline':float(metric['base'].mean()),'vs_base':{k:comp(k,'base') for k in variants},
                   'vs_exact':{k:comp(k,'exact') for k in variants if k.startswith('exact_and')},
                   'vs_controls':{k:comp('cross',k) for k in ('swapped_buyer','swapped_item')}}
    (HERE/'results.json').write_text(json.dumps(dict(source=pairs,fit=int(np.unique(f[fit]).size),coefficients=coef,waves=out),indent=2)+'\n')
    for w,z in out.items():print(w,{k:round(z['vs_base'][k]['delta'],6) for k in variants},flush=True)
if __name__=='__main__':main()
