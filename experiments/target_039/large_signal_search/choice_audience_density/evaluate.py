import json
import numpy as np
import polars as pl
from .data import HERE,WORK
from ..choice_expert.evaluate import components,ranked_metrics,official_scorer,FIT_END,TUNE_END,calibration
from ..organic_choices.evaluate import baselines
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import apply,depths,HERE as EXACT
from ..exact_covisits.release.features import VAL
def matched(f,it,cat,y,base,raw,coef):
    a,n=components(f);status={k:[] for k in raw};count=0
    for start,size in zip(a,n):
        sl=np.arange(start,start+size);posit=sl[y[sl]>0]
        pp=[];nn=[]
        for p in posit:
            elig=sl[(y[sl]==0)&(cat[sl]==cat[p])]
            if not len(elig):continue
            diff=abs(base[p]-base[elig]);sel=elig[np.lexsort((it[elig],diff))[0]]
            if abs(base[p]-base[sel])<=max(3,size//10):pp.append(p);nn.append(sel)
        if pp:
            count+=len(pp)
            for name,sc in raw.items():
                dh=(sc[pp]-sc[nn])*np.sign(coef[name]['expert'])
                status[name].append(np.mean((dh>0)+.5*(dh==0)))
    return dict(feeds=len(status['real']),pairs=count,fraction_with_positive_above={k:float(np.mean(v)) for k,v in status.items()})
def main():
    raw,fit,_,models,_=baselines();k,old,new=arrays('val')
    x=pl.read_parquet(WORK/'official.parquet')
    cols=['feed_id','item_id','target']
    assert raw.select(cols).equals(x.select(cols).cast(raw.select(cols).schema))
    f,it,t,y=[raw[k].to_numpy() for k in ('feed_id','item_id','timestamp','target')]
    st,n=components(f)
    cat=(pl.read_parquet(str(VAL/'*.parquet'),columns=cols[:2]+['category_id']).explode('item_id','category_id').sort(cols[:2]))
    assert cat.select(cols[:2]).cast(raw.select(cols[:2]).schema).equals(raw.select(cols[:2]))
    base=apply(models['choice_release'],old,new,f,json.loads((EXACT/'submission.json').read_text())['calibration'])
    feat={s:x[s].to_numpy() for s in ['real','sham','exposure','cosine']}
    scores={'base':base};w={}
    for s,v in feat.items():scores[s],w[s]=calibration(base,v,y,f,fit,st,n)
    out={}
    for wave,m in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=f[m],it[m],y[m];r={};nd={};top={}
        for name,v in scores.items():
            v=v[m];r[name]=depths(v,ff,ii,yy);nd[name],top[name]=ranked_metrics(v,ff,ii,yy)
            np.testing.assert_allclose(nd[name].mean(),official_scorer()(pl.DataFrame(dict(feed_id=ff,target=yy,score=v)))['ndcg'],rtol=0,atol=1e-12)
        def comp(s,ref):
            v,b=r[s],r[ref];d=nd[s]-nd[ref]
            return dict(ndcg=float(nd[s].mean()),delta=float(d.mean()),first_fixed=int(((yy[top[s]]>0)&(yy[top[ref]]==0)).sum()),first_lost=int(((yy[top[s]]==0)&(yy[top[ref]]>0)).sum()),
                        deep_to_10=int(((b>30)&(v<=10)&(yy>0)).sum()),top10_to_deep=int(((b<=10)&(v>30)&(yy>0)).sum()),deep_to_30=int(((b>30)&(v<=30)&(yy>0)).sum()),top30_to_deep=int(((b<=30)&(v>30)&(yy>0)).sum()))
        covered=x['competitors'].to_numpy()[m]>0
        out[wave]=dict(feeds=len(nd['base']),candidates=len(ff),positive=int(yy.sum()),deep=int(((r['base']>30)&(yy>0)).sum()),
              covered=int(covered.sum()),covered_positive=int(yy[covered].sum()),covered_deep=int(((r['base']>30)&(yy>0)&covered).sum()),base=float(nd['base'].mean()),
              to_base={s:comp(s,'base') for s in feat},real_to_controls={s:comp('real',s) for s in ['sham','exposure','cosine']},
              matched=matched(ff,ii,cat['category_id'].to_numpy()[m],yy,r['base'],{s:v[m] for s,v in feat.items()},w))
    result=dict(fit_feeds=int(fit[st].sum()),weights=w,waves=out)
    (HERE/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print([(w,x['to_base']['real'],x['real_to_controls']['sham']) for w,x in out.items()])
if __name__=='__main__':main()
