"""Keep the same labeled training windows and teacher smoothing while testing position standardization."""
import json
import numpy as np

from .train import data,regime,as_regime,fit,HERE,WORK
from ..choice_expert.evaluate import components,FIT_END,TUNE_END,ranked_metrics
from ..organic_choices.evaluate import baselines
from ..cross_category_audience.evaluate import combine
from ..exact_covisits.recent.release import apply, arrays, HERE as COV
from ..all_shards_boost.evaluate import measure


def main():
    manifest=json.loads((HERE/'source.json').read_text())
    d,x,st,n=data('production')
    y,t,f=[d[k].to_numpy() for k in ('target','timestamp','feed_id')]
    lo,hi=manifest['cutoffs']
    early=t<lo
    mid=(t>=lo)&(t<hi)
    a,q,last=regime(d,st,n)
    nuisance=np.column_stack((x,np.repeat(np.column_stack((np.log1p(last),q)).astype('f4'),n,axis=0)))
    e=nuisance[early]; m=nuisance[mid]
    plain=fit(e,y[early],'binary',95)
    conditional=fit(as_regime(e,a[early]),y[early],'binary',95,categories=(0,e.shape[1]))
    ordinary=plain.predict(m,num_threads=4).astype('f4')
    observed=conditional.predict(as_regime(m,a[mid]),num_threads=4).astype('f4')
    del e,m,nuisance
    dv,v,_,_=data('val')
    s2,n2=components(f[mid])
    weights=np.repeat(1./n2,n2).astype('f4')
    weights/=weights.mean()
    xv=x[mid]
    out={}
    for k,target in [('soft_ordinary',ordinary),('soft_observed',observed)]:
        response=target-np.repeat(np.add.reduceat(target,s2)/n2,n2)
        student=fit(xv,response,'regression',120,w=weights)
        out[k]=student.predict(v,num_threads=4).astype('f4')
        print('Trained',k,flush=True)
    np.savez(WORK/'soft-controls.npz',**out)
    gold,fitrows,_,archive,_=baselines()
    keys=['feed_id','item_id','target']
    assert dv.select(keys).cast(gold.select(keys).schema).equals(gold.select(keys))
    f,i,y,t=[gold[k].to_numpy() for k in ('feed_id','item_id','target','timestamp')]
    k,old,new=arrays('val')
    assert k.cast(gold.select(keys[:2]).schema).equals(gold.select(keys[:2]))
    base=apply(archive['choice_release'],old,new,f,json.loads((COV/'submission.json').read_text())['calibration'])
    refs=np.load(WORK/'scores.npz')
    out['uniform']=refs['outcome']
    z={k:[val] for k,val in out.items()}
    z['uniform_minus_soft_ordinary']=[out['uniform']-out['soft_ordinary']]
    z['uniform_minus_soft_observed']=[out['uniform']-out['soft_observed']]
    z['ordinary_and_uniform']=[out['soft_ordinary'],out['uniform']-out['soft_ordinary']]
    scores={};coef={}
    for k,inp in z.items():
        scores[k],coef[k]=combine(base.astype(float),inp,y,fitrows,f)
    results=measure(gold,base,scores)
    for w,m in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        row=results[w]
        row['native']={k:float(ranked_metrics(val[m],f[m],i[m],y[m])[0].mean()) for k,val in out.items()}
        row['nested_delta']=row['scores']['ordinary_and_uniform']['ndcg']-row['scores']['soft_ordinary']['ndcg']
        print(w,row['native'],row['nested_delta'],flush=True)
    (HERE/'soft-teachers.json').write_text(json.dumps(dict(weights=coef,waves=results),indent=2)+'\n')


if __name__=='__main__':
    main()
