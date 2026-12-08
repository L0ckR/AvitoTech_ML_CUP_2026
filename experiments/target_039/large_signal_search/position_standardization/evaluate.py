"""Compare pseudo-label estimators on identical randomized candidates and the full metric."""
import json
import numpy as np
import polars as pl
from .train import HERE, WORK, ARMS
from ..organic_choices.evaluate import baselines
from ..cross_category_audience.evaluate import combine
from ..exact_covisits.recent.release import apply, arrays, HERE as COV
from ..choice_expert.evaluate import FIT_END, TUNE_END, ranked_metrics
from ..all_shards_boost.evaluate import measure
from ..revisit_duels.evaluate import movement


def main():
    d,fit,_,archive,_ = baselines()
    keys=['feed_id','item_id','target']
    check=pl.read_parquet(WORK/'keys.parquet')
    assert check.cast(d.select(keys).schema).equals(d.select(keys))
    f,i,y,t=[d[k].to_numpy() for k in ('feed_id','item_id','target','timestamp')]
    k,old,new=arrays('val')
    assert k.cast(d.select(keys[:2]).schema).equals(d.select(keys[:2]))
    base=apply(archive['choice_release'],old,new,f,json.loads((COV/'submission.json').read_text())['calibration'])
    z=np.load(WORK/'scores.npz')
    scores={};weights={}
    inputs={name:z[name] for name in ARMS}
    inputs['augmented_residual']=z['augmented']-z['ordinary']
    inputs['shuffled_residual']=z['shuffled']-z['ordinary']
    for name,raw in inputs.items():
        scores[name],weights[name]=combine(base.astype(float),[raw],y,fit,f)
    for name in ('augmented','shuffled'):
        label='ordinary_and_'+name
        scores[label],weights[label]=combine(base.astype(float),[z['ordinary'],z[name]-z['ordinary']],y,fit,f)
    waves=measure(d,base,scores)
    for w,ok in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        waves[w]['native']={arm:float(ranked_metrics(z[arm][ok],f[ok],i[ok],y[ok])[0].mean()) for arm in ARMS}
        waves[w]['augmented_vs']={name:movement(scores['augmented'],v,f,i,y,ok) for name,v in
                                  [('incumbent',base),('ordinary',scores['ordinary']),
                                   ('outcome',scores['outcome']),('shuffled',scores['shuffled'])]}
        waves[w]['nested']={name:float(waves[w]['scores']['ordinary_and_'+name]['ndcg']-waves[w]['scores']['ordinary']['ndcg']) for name in ('augmented','shuffled')}
        print(w,{k:round(x['delta'],6) for k,x in waves[w]['scores'].items()},flush=True)
    (HERE/'results.json').write_text(json.dumps(dict(weights=weights,waves=waves),indent=2)+'\n')


if __name__=='__main__':
    main()
