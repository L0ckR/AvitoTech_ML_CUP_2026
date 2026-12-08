import json
from pathlib import Path
import numpy as np
import polars as pl
from ..analog_witness.evaluate import flags,frozen
from ..exact_covisits.recent.release import apply,depths
from ..exact_covisits.recent.data import HERE as EXACT
from ..choice_expert.evaluate import FIT_END,TUNE_END,components,ranked_metrics,official_scorer,BINS,transfer
from ..cross_category_audience.evaluate import combine
from ..organic_choices.evaluate import baselines
HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-collaborative-paths')
def features(arr,old,new):
    missing=~(old|new)
    r,c=arr[:,0],arr[:,1]
    def transform(v):
        aud,users,terms,paths,weighted,disjoint,rare=v.T
        return dict(binary=(terms>0).astype('f4'),two=(terms>=2).astype('f4'),strict=disjoint,
                    strength=np.log1p(weighted/np.sqrt(1+aud)),rare=(rare>0).astype('f4'),count=np.log1p(terms),degree=np.log1p(aud))
    x,z=transform(r),transform(c)
    return dict(primary=[x['binary']*missing],control=[z['binary']*missing],difference=[(x['binary']-z['binary'])*missing],
          two=[x['two']*missing],independent=[x['strict']*missing],rare=[x['rare']*missing],
          all_rows=[x['binary']],degree=[x['degree']*missing],strength=[x['strength']*missing],
          joint=[x[k]*missing for k in ('binary','rare','strength','degree')],sham_joint=[z[k]*missing for k in ('binary','rare','strength','degree')])
def main():
    raw,fit,_,bases,_=baselines()
    f,t,i,y=[raw[k].to_numpy() for k in ['feed_id','timestamp','item_id','target']]
    result={};weights={};judge=official_scorer();bins=json.loads(BINS.read_text())['bins']
    for bank in ['recent','lag']:
        arr=np.fromfile(WORK/(bank+'-val')/'paths.bin','f4').reshape(-1,2,7)
        assert len(arr)==len(y) and np.array_equal(arr[:,0,0],arr[:,1,0])
        old,new=flags('val',bank);missing=~(old|new)
        base=apply(bases['choice_release'],old,new,f,json.loads((EXACT/'submission.json').read_text())['calibration'])
        scores={'base':base}
        for k,v in features(arr,old,new).items():
            if bank=='recent':scores[k],weights[k]=combine(base.astype(float),v,y,fit,f)
            else:scores[k]=frozen(base,v,f,weights[k])
        out={}
        for wave,ok in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
            ff,ii,yy=f[ok],i[ok],y[ok];a,n=components(ff);nd={};top={}
            for k,v in scores.items():
                nd[k],top[k]=ranked_metrics(v[ok],ff,ii,yy)
                np.testing.assert_allclose(nd[k].mean(),judge(pl.DataFrame(dict(feed_id=ff,target=yy,score=v[ok])))['ndcg'],atol=1e-12,rtol=0)
            r=depths(base[ok],ff,ii,yy);first=np.minimum.reduceat(np.where(yy>0,r,r.max()+1),a)
            def cmp(k,ref):
                diff=nd[k]-nd[ref];rr=depths(scores[k][ok],ff,ii,yy)
                return dict(delta=float(diff.mean()),weighted=transfer(diff,n,bins),short=float(diff[n<=50].mean()),long=float(diff[n>=120].mean()),
                   top_fixed=int(((yy[top[k]]>0)&(yy[top[ref]]==0)).sum()),top_lost=int(((yy[top[k]]==0)&(yy[top[ref]]>0)).sum()),
                   deep_to_top30=int(((yy>0)&(r>30)&(rr<=30)).sum()),deep_to_top10=int(((yy>0)&(r>30)&(rr<=10)).sum()))
            masks={k:missing[ok]&m for k,m in {'any':arr[ok,0,2]>0,'sham':arr[ok,1,2]>0,'strict':arr[ok,0,5]>0}.items()}
            cover={}
            for k,m in masks.items():cover[k]=dict(rows=int(m.sum()),positives=int(yy[m].sum()),deep_positive=int(((yy>0)&m&(r>30)).sum()),first_deep_feeds=int(((first>30)&np.maximum.reduceat((yy>0)&m,a)).sum()))
            out[wave]=dict(feeds=len(n),baseline=float(nd['base'].mean()),coverage=cover,vs_base={k:cmp(k,'base') for k in scores if k!='base'},vs_control=cmp('primary','control'))
        result[bank]=out
    (HERE/'results.json').write_text(json.dumps(dict(weights=weights,waves=result),indent=2)+'\n')
    for b,z in result.items():
        for w,v in z.items():print(b,w,v['coverage']['any'],{k:round(s['delta'],6) for k,s in v['vs_base'].items()})
if __name__=='__main__':main()
