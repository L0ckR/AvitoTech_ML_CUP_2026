import json
import numpy as np
import polars as pl
from .data import HERE,WORK,VAL
from ..choice_expert.evaluate import components,ranked_metrics,official_scorer,FIT_END,TUNE_END,calibration
from ..organic_choices.evaluate import baselines
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import apply,depths,HERE as EXACT
def main():
    raw,fit,_,models,_=baselines();k,old,new=arrays('val')
    cols=['feed_id','item_id','target'];pred=pl.read_parquet(WORK/'val.parquet').sort('feed_id','item_id')
    assert pred.select(cols).cast(raw.select(cols).schema).equals(raw.select(cols))
    assert k.cast(raw.select(cols[:2]).schema).equals(raw.select(cols[:2]))
    f,it,t,y=[raw[s].to_numpy() for s in ('feed_id','item_id','timestamp','target')]
    st,n=components(f)
    base=apply(models['choice_release'],old,new,f,json.loads((EXACT/'submission.json').read_text())['calibration'])
    cat=(pl.read_parquet(str(VAL/'*.parquet'),columns=['feed_id','item_id','category_id','item_id__embedding_idx']).explode('item_id','category_id','item_id__embedding_idx').sort('feed_id','item_id'))
    assert cat.select(cols[:2]).cast(raw.select(cols[:2]).schema).equals(raw.select(cols[:2]))
    ok=cat['item_id__embedding_idx'].to_numpy()>=0
    def neutral(sc):
        avg=np.add.reduceat(np.where(ok,sc,0.).astype('f8'),st)/np.add.reduceat(ok.astype('i4'),st).clip(1)
        return np.where(ok,sc,np.repeat(avg,n))
    x={s:pred[s].to_numpy() for s in ['real','wrong','item','real_intrinsic','real_wrong']}
    x['personal']=x['real']-x['item']
    x['within_model_personal']=x['real']-x['real_intrinsic']
    x['fixed_model_context_change']=x['real']-x['real_wrong']
    x['wrong_minus_item']=x['wrong']-x['item']
    x['personal_missing_neutral']=neutral(x['personal'])
    scores={'base':base};w={}
    for s,v in x.items():scores[s],w[s]=calibration(base,v,y,f,fit,st,n)
    out={}
    for wave,q in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=f[q],it[q],y[q];nd={};tops={};rk={}
        for s,v in scores.items():
            a=v[q];nd[s],tops[s]=ranked_metrics(a,ff,ii,yy);rk[s]=depths(a,ff,ii,yy)
            np.testing.assert_allclose(nd[s].mean(),official_scorer()(pl.DataFrame(dict(feed_id=ff,target=yy,score=a)))['ndcg'],rtol=0,atol=1e-12)
        def contrast(s,ref):
            r,b=rk[s],rk[ref];d=nd[s]-nd[ref]
            return dict(ndcg=float(nd[s].mean()),delta=float(d.mean()),first_fixed=int(((yy[tops[s]]>0)&(yy[tops[ref]]==0)).sum()),first_lost=int(((yy[tops[s]]==0)&(yy[tops[ref]]>0)).sum()),deep_to_10=int(((b>30)&(r<=10)&(yy>0)).sum()),top10_to_deep=int(((b<=10)&(r>30)&(yy>0)).sum()),deep_to_30=int(((b>30)&(r<=30)&(yy>0)).sum()),top30_to_deep=int(((b<=30)&(r>30)&(yy>0)).sum()),improved=int((d>1e-12).sum()),worsened=int((d< -1e-12).sum()))
        out[wave]=dict(feeds=len(nd['base']),base=float(nd['base'].mean()),candidates=len(ff),missing_vector=int((~ok[q]).sum()),deep_positives=int(((rk['base']>30)&(yy>0)).sum()),
                       to_base={s:contrast(s,'base') for s in x},real_to_item=contrast('real','item'),real_to_wrong=contrast('real','wrong'),personal_to_same_sham=contrast('personal','wrong_minus_item'),
                       raw_standalone_ndcg={s:float(ranked_metrics(v[q],ff,ii,yy)[0].mean()) for s,v in x.items()})
    data=dict(fit_feeds=int(fit[st].sum()),weights=w,waves=out)
    (HERE/'results.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print([(k,v['to_base']['personal'],v['real_to_wrong']) for k,v in out.items()])
if __name__=='__main__':main()
