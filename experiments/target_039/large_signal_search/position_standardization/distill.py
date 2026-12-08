"""Isolate cross-fitted, response-based distillation at fixed source buyers, labels and student capacity."""
import json
import numpy as np
import polars as pl
from .train import data,regime,fit,permute_residual,HERE,WORK
from ..witness_choice.stage import WORK as SOURCE
from ..choice_expert.evaluate import components,FIT_END,TUNE_END,ranked_metrics
from ..organic_choices.evaluate import baselines
from ..cross_category_audience.evaluate import combine
from ..exact_covisits.recent.release import apply, arrays, HERE as COV
from ..all_shards_boost.evaluate import measure
from ..revisit_duels.evaluate import movement


def main():
    source=json.loads((HERE/'source.json').read_text())
    d,x,st,n=data('production')
    f,i,t,y=[d[k].to_numpy() for k in ('feed_id','item_id','timestamp','target')]
    roster=pl.read_parquet(SOURCE/'production/roster.parquet').sort('feed_id')
    assert roster['user_id'].n_unique()==len(n) and np.array_equal(roster['feed_id'],f[st])
    mask=t<source['cutoffs'][1]
    h=(roster['user_id'].hash(seed=57279).to_numpy()%2).astype('i4')
    halves=np.repeat(h,n)[mask]
    _,q,last=regime(d,st,n)
    full=np.column_stack((x,np.repeat(np.column_stack((np.log1p(last),q)).astype('f4'),n,axis=0)))[mask]
    yy=y[mask]
    soft=np.empty(len(yy),'f4')
    for fold in range(2):
        selected=halves==fold
        teacher=fit(full[~selected],yy[~selected],'binary',95)
        soft[selected]=teacher.predict(full[selected],num_threads=4).astype('f4')
        print('OOF teacher',fold,flush=True)
    del full
    u=x[mask]; ff=f[mask]; cat=d['category_id'].to_numpy()[mask]
    shuffled,perm=permute_residual(soft,ff,cat)
    st1,n1=components(ff)
    w=np.repeat(1./n1,n1).astype('f4'); w/=w.mean()
    labels={'raw':yy,'distilled':.5*yy+.5*soft,'sham':.5*yy+.5*shuffled,'all_soft':soft}
    dv,v,_,_=data('val')
    held=~mask
    held_x=x[held]
    z={};logged={}
    for name,target in labels.items():
        target=target.astype('f4')
        target=target-np.repeat(np.add.reduceat(target,st1)/n1,n1)
        model=fit(u,target,'regression',120,w=w)
        logged[name]=float(ranked_metrics(model.predict(held_x,num_threads=4),f[held],i[held],y[held])[0].mean())
        z[name]=model.predict(v,num_threads=4).astype('f4')
        print('Student',name,logged[name],flush=True)
    np.savez(WORK/'distilled.npz',**z)
    gold,fitrows,_,archive,_=baselines()
    keys=['feed_id','item_id','target']
    assert dv.select(keys).cast(gold.select(keys).schema).equals(gold.select(keys))
    f,i,y,t=[gold[k].to_numpy() for k in ('feed_id','item_id','target','timestamp')]
    k,old,new=arrays('val')
    assert k.cast(gold.select(keys[:2]).schema).equals(gold.select(keys[:2]))
    base=apply(archive['choice_release'],old,new,f,json.loads((COV/'submission.json').read_text())['calibration'])
    inputs={k:[a] for k,a in z.items()}
    inputs['raw_plus_distilled']=[z['raw'],z['distilled']-z['raw']]
    inputs['raw_plus_sham']=[z['raw'],z['sham']-z['raw']]
    scores={};coef={}
    for name,extra in inputs.items():
        scores[name],coef[name]=combine(base.astype(float),extra,y,fitrows,f)
    waves=measure(gold,base,scores)
    for name,ok in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        row=waves[name]
        row['native']={k:float(ranked_metrics(a[ok],f[ok],i[ok],y[ok])[0].mean()) for k,a in z.items()}
        row['distilled_vs']={k:movement(scores['distilled'],s,f,i,y,ok) for k,s in
                            [('incumbent',base),('raw',scores['raw']),('sham',scores['sham'])]}
        row['nested_delta']=row['scores']['raw_plus_distilled']['ndcg']-row['scores']['raw']['ndcg']
        print(name,row['native'],row['nested_delta'],flush=True)
    report=dict(feeds=len(n1),rows=len(soft),permuted=perm,teacher_fold_feeds=np.bincount(halves[st1]).tolist(),
                source_held=logged,weights=coef,waves=waves)
    (HERE/'distilled.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
