"""Single cohort exposure-age coefficient and its exact gate ceiling."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from .build import HERE,levels,make,load
from .evaluate import mapping
from ..organic_choices.evaluate import baselines
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import apply,HERE as RELEASE
from ..cross_category_audience.evaluate import combine
from ..choice_expert.evaluate import FIT_END,TUNE_END,components,ranked_metrics,official_scorer

def main():
    raw,fit,_,scores,_=baselines();keys,old,rec=arrays('val')
    assert raw.select('feed_id','item_id').equals(keys.cast(raw.select('feed_id','item_id').schema))
    f,i,y,t=[raw[s].to_numpy() for s in ['feed_id','item_id','target','timestamp']]
    _,ix,ok=mapping(i,load('id'),load('ix'));q={}
    base=apply(scores['choice_release'],old,rec,f,json.loads((RELEASE/'submission.json').read_text())['calibration'])
    st,_=components(f);cut=np.median(t[st][fit[st]]);summary={}
    for name in ['observed','control']:
        a=make(i,ix,name,levels(name))[:,1];a[ok]-=a[fit&ok].mean()
        study={}
        for subset,fitmask in [('all',fit),('first',fit&(t<=cut)),('last',fit&(t>cut))]:
            s,w=combine(base.astype(float),[a],y,fitmask,f)
            row={'weight':w,'waves':{}}
            for label,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
                ff,yy,ii=f[mask],y[mask],i[mask];b,_=ranked_metrics(base[mask],ff,ii,yy);v,_=ranked_metrics(s[mask],ff,ii,yy)
                np.testing.assert_allclose(v.mean(),official_scorer()(pl.DataFrame(dict(feed_id=ff,target=yy,score=s[mask])))['ndcg'],atol=1e-12,rtol=0)
                delta=v-b
                row['waves'][label]={'delta':float(delta.mean()),'perfect_gate':float(delta.clip(0).mean()),'helped':int((delta>0).sum()),'hurt':int((delta<0).sum())}
            study[subset]=row
        summary[name]=study
    (HERE/'scalar.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary,flush=True)
if __name__=='__main__':main()
