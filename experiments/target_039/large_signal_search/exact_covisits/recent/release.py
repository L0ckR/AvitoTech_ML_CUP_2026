"""Freeze separate OOF weights for old and recently observed exact co-visits and validate submitted scores."""
import json
import tempfile
from pathlib import Path
import numpy as np
import polars as pl
from evaluate import write_submission
from .evaluate import arrays
from .data import HERE,WORK
from ..release.submit import reconstruct_choice,choice
from ...organic_choices.evaluate import baselines
from ...cross_category_audience.evaluate import combine
from ...choice_expert.evaluate import FIT_END,TUNE_END,BINS,centered,components,ranked_metrics,official_scorer,transfer

OUT=HERE/'submission-choice-covisits-two-periods.parquet'

def apply(b,old,new,feed,w):
    st,n=components(feed);mu=np.asarray(w['coef']);scale=np.asarray(w['scale'])
    # Use an identical precision and accumulation order to the calibration design matrix.
    x=np.column_stack((b.astype(float),centered(old.astype(float),st,n)/scale[0],
                       centered(new.astype(float),st,n)/scale[1]))
    return (x@mu).astype('f4')

def depths(s,f,ii,y):
    a,n=components(f);o=np.lexsort((ii,y,-s,f));r=np.empty(len(f),'i4');r[o]=np.arange(len(f))-np.repeat(a,n)+1
    return r

def main():
    result=json.loads((HERE/'results.json').read_text());w=result['weights']['two_weights']
    keys,old,recent=arrays('val');raw,fit,_,base,receipt=baselines()
    assert raw.select('feed_id','item_id').equals(keys.cast(raw.select('feed_id','item_id').schema))
    ff,tt,ii,yy=[raw[k].to_numpy() for k in ['feed_id','timestamp','item_id','target']]
    score=apply(base['choice_release'],old,recent,ff,w)
    st,n=components(ff); cutoff=int(np.median(tt[st][fit[st]]))
    half_weights={};half_preds={}
    for k,m in [('first',fit&(tt<=cutoff)),('second',fit&(tt>cutoff))]:
        half_preds[k],half_weights[k]=combine(base['choice_release'].astype(float),[old,recent],yy,m,ff)
    judge=official_scorer();metrics={};bins=json.loads(BINS.read_text())['bins']
    for wave,m in [('early',(tt>FIT_END)&(tt<=TUNE_END)),('late',tt>TUNE_END)]:
        f,t,i,y=ff[m],tt[m],ii[m],yy[m];a,n=components(f)
        nd,top=ranked_metrics(score[m],f,i,y);newrank=depths(score[m],f,i,y)
        np.testing.assert_allclose(nd.mean(),result['waves'][wave]['versus_base']['two_weights']['ndcg'],atol=1e-12)
        sig=judge(pl.DataFrame(dict(feed_id=f,target=y,score=score[m])))['ndcg'];np.testing.assert_allclose(nd.mean(),sig,atol=1e-12)
        out={}
        for name,prior in base.items():
            ref,bt=ranked_metrics(prior[m],f,i,y);r=depths(prior[m],f,i,y);d=nd-ref
            def seg(z):
                return dict(feeds=int(z.sum()),ndcg=float(nd[z].mean()),baseline=float(ref[z].mean()),delta=float(d[z].mean()),
                            first_fixed=int(((y[top[z]]>0)&(y[bt[z]]==0)).sum()),first_lost=int(((y[top[z]]==0)&(y[bt[z]]>0)).sum()))
            row={k:seg(mask) for k,mask in [('all',n>0),('short',n<=50),('mid',(n>50)&(n<120)),('long',n>=120)]}
            row.update(dict(public_length_weighted_delta=transfer(d,n,bins),deep_positive_promoted_top10=int(((r>30)&(newrank<=10)&(y>0)).sum()),
                            top10_positive_demoted_deep=int(((r<=10)&(newrank>30)&(y>0)).sum()),
                            deep_to_top30=int(((r>30)&(newrank<=30)&(y>0)).sum()),top30_to_deep=int(((r<=30)&(newrank>30)&(y>0)).sum())))
            out[name]=row
        for name,pred in half_preds.items():
            ndh,_=ranked_metrics(pred[m],f,i,y)
            out[name+'_only_half_gain_to_choice']=float(ndh.mean()-out['choice_release']['all']['baseline'])
        metrics[wave]=out
    tt,ot,nt=arrays('test');k,b,s,n,pre=reconstruct_choice()
    assert tt.cast(k.schema).equals(k)
    f=k['feed_id'].to_numpy();pred=apply(b,ot,nt,f,w)
    # The only possible increments in an uncentred slate are the four distinct sums below.
    w0,w1,w2=w['coef'];bonuses=np.array([w1/w['scale'][0],w2/w['scale'][1]])/w0
    numerator=b.astype(float)+ot*bonuses[0]+nt*bonuses[1]
    offset=np.repeat(np.add.reduceat(ot.astype(float),s)/n*bonuses[0]+np.add.reduceat(nt.astype(float),s)/n*bonuses[1],n)
    check=(w0*(numerator-offset)).astype('f4')
    np.testing.assert_allclose(check,pred,rtol=0,atol=5e-7)
    assert np.isfinite(pred).all() and len(pred)==2_904_806 and len(s)==28_595
    with tempfile.NamedTemporaryFile(dir=HERE,suffix='.parquet',delete=False) as handle:path=Path(handle.name)
    try:
        write_submission(k.with_columns(pl.Series('score',pred)),choice.TEMPLATE,path)
        back=pl.read_parquet(path);template=pl.read_parquet(choice.TEMPLATE)
        assert back.schema==template.schema==choice.SCHEMA and back.select(choice.KEYS).equals(template.select(choice.KEYS))
        np.testing.assert_array_equal(back.sort(choice.KEYS)['score'].to_numpy(),pred)
        path.replace(OUT)
    finally:
        if path.exists():path.unlink()
    r=dict(file=OUT.name,sha256=choice.digest(OUT),keys_verified=choice.digest(choice.TEMPLATE),
           count_rows=len(k),count_feeds=len(s),old_only=int((ot&~nt).sum()),recent_only=int((~ot&nt).sum()),both=int((ot&nt).sum()),
           bonus_in_base_logit_units=bonuses.tolist(),calibration=w,chronological_half_weights=half_weights,waves=metrics)
    (HERE/'submission.json').write_text(json.dumps(r,indent=2)+'\n')
    print([(w, v['public_predecessor']['all'],v['choice_release']['all'],v['first_only_half_gain_to_choice'],v['second_only_half_gain_to_choice']) for w,v in metrics.items()])
if __name__=='__main__':main()
