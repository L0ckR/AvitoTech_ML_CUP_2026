"""Direct check of earlier catalogue demand on complete subsequent shown candidate sets of disjoint buyers."""
import json
import numpy as np
import polars as pl
from scipy.special import logit
from .source import CUT,HERE,WORK,ROSTER,prepare,code
from .dense import Catalogue,train,predict,RAW_TRAIN
from .evaluate import exact
from ..equality_groups.commercial.data import DEMAND_END, WORK as COMMERCIAL
from ..choice_expert.evaluate import ranked_metrics,official_scorer


def read():
    cache=WORK/'chronological_complete.parquet'
    if cache.exists():
        return pl.read_parquet(cache)
    cols=['feed_id','item_id','pos','last','target','timestamp','user_id','f4','f5','size','category_id']
    shown=(pl.scan_parquet(str(COMMERCIAL/'train/*.parquet')).filter(pl.col('timestamp')>=DEMAND_END)
           .select(cols).sort('feed_id','pos','item_id').collect())
    paths=sorted(json.loads(ROSTER.read_text()).values())
    early=prepare(paths).filter(pl.col('timestamp')<CUT)['user_id']
    assert not np.intersect1d(shown['user_id'],early).size
    feeds=shown['feed_id'].unique()
    keys=['feed_id','item_id','pos']
    rows=(pl.scan_parquet(paths).filter(pl.col('feed_id').is_in(feeds.implode()))
          .select(*keys,'item_id__embedding_idx').explode('item_id','pos','item_id__embedding_idx')
          .sort('feed_id','pos','item_id').collect())
    assert rows.select(keys).equals(shown.select(keys))
    result=shown.with_columns(rows['item_id__embedding_idx'],pl.col('size').alias('n'))
    assert result.group_by('feed_id').agg(pl.len().eq(pl.first('size')).alias('ok'))['ok'].all()
    result.write_parquet(cache)
    return result


def main():
    d=read();catalogue=Catalogue();models=train(catalogue,0)
    items,cc,ff,y,uid,ix=[d[k].to_numpy() for k in ['item_id','category_id','feed_id','target','user_id','item_id__embedding_idx']]
    cm,arms,cold=exact(catalogue,items,cc,0);scores=predict(models,RAW_TRAIN,ix,cc)
    position=logit(np.load(WORK/'propensity.npy')[1-uid%2,code(d)])
    scores.update(position=position)
    scores['prior_general']=cm[:,4]
    for arm in ['general','real','shuffled']:
        scores['position_plus_'+arm]=position+.5*scores[arm]
        if arm!='general':
            scores['prior_'+arm]=cm[:,4]+arms[arm][:,0]
            scores['position_plus_prior_'+arm]=position+.35*scores['prior_'+arm]
            scores['position_plus_exact_'+arm]=position+.5*scores[arm]+.35*arms[arm][:,0]
    nd={};ref=official_scorer();summary={}
    for k,v in scores.items():
        v=v.astype(np.float32);nd[k],top=ranked_metrics(v,ff,items,y)
        official=ref(d.select('feed_id','target').with_columns(pl.Series('score',v)))
        np.testing.assert_allclose(official['ndcg'],nd[k].mean(),atol=1e-12,rtol=0)
        summary[k]={'NDCG':float(nd[k].mean()),'first_positive':int(y[top].sum())}
    pairs=[('real','shuffled'),('real','general'),('position_plus_real','position_plus_shuffled'),
           ('position_plus_exact_real','position_plus_exact_shuffled'),('position_plus_real','position'),
           ('prior_real','prior_shuffled'),('position_plus_prior_real','position_plus_prior_shuffled')]
    res={'snapshot_boundary_training_exclusive':CUT,'snapshot_boundary_held_inclusive':DEMAND_END,'known_buyers':int(np.unique(uid).size),
         'feeds':int(np.unique(ff).size),'impressions':len(y),'positive_rows':int(y.sum()),'user_intersection_with_early_source':0,
         'scores':summary,'contrasts':{a+'_minus_'+b:float((nd[a]-nd[b]).mean()) for a,b in pairs}}
    (HERE/'forward_shown.json').write_text(json.dumps(res,indent=2)+'\n');print(res,flush=True)


if __name__=='__main__':
    main()
