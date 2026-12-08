"""Read frozen students on production slates separately by an archived order-only diagnostic."""
import json
import lightgbm as lgb
import numpy as np
import polars as pl
from .train import HERE, WORK, ARMS, data
from ..choice_expert.evaluate import components, ranked_metrics


def main():
    manifest=json.loads((HERE/'source.json').read_text())
    d,x,st,n=data('production')
    sel=d['timestamp'].to_numpy()>=manifest['cutoffs'][1]
    d=d.filter(pl.Series(sel))
    x=x[sel]
    f,i,y=[d[k].to_numpy() for k in ('feed_id','item_id','target')]
    starts,_=components(f)
    diag=pl.read_parquet(HERE.parents[1]/'position_permutation/per_feed.parquet',
                         columns=['feed_id','observed_pit','central80'])
    groups=pl.DataFrame({'feed_id':f[starts]}).join(diag,on='feed_id',how='left',maintain_order='left',validate='1:1')
    sel1=groups['central80'].fill_null(False).to_numpy()
    sel2=(groups['observed_pit']>.95).fill_null(False).to_numpy()
    assert not np.any(sel1&sel2)
    metric={}
    for name in ARMS:
        model=lgb.Booster(model_file=str(WORK/(name+'.txt')))
        pred=model.predict(x,num_threads=3)
        metric[name]=ranked_metrics(pred,f,i,y)[0]
        np.testing.assert_allclose(metric[name].mean(),manifest['source_held_logged_ndcg'][name],atol=1e-12,rtol=0)
    results={}
    for k,m in [('permutation_central_80',sel1),('strongly_ordered',sel2),('all',np.ones_like(sel1))]:
        results[k]=dict(feeds=int(m.sum()),ndcg={j:float(v[m].mean()) for j,v in metric.items()},
                       delta_vs_ordinary={j:float((v[m]-metric['ordinary'][m]).mean()) for j,v in metric.items()})
    (HERE/'held-source.json').write_text(json.dumps(results,indent=2)+'\n')
    print(results,flush=True)


if __name__=='__main__':
    main()
