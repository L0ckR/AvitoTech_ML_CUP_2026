"""Estimate how much of the local/public gap is explained by observed slate composition."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
GATE = HERE.parents[1]/'position_permutation/refit/gate120/per_feed.parquet'
VAL = Path('/tmp/avito-model-plan/real_val/impressions')
TEST = Path('/tmp/avito-ml-cup-2026/neural-raw/test/impressions')
FIT_END = 1790110848


def features(path):
    raw = pl.scan_parquet(str(path/'*.parquet'))
    length = pl.col('item_id').list.len()
    cat = pl.col('category_id')
    return raw.select('feed_id','timestamp','user_id',length.alias('n'),
        pl.col('history__item_id').list.len().alias('h'),pl.col('history__item_id').list.n_unique().alias('unique_h'),
        (pl.col('user_id')==0).alias('anonymous'), pl.col('user_embedding').list.eval(pl.element().cast(pl.Float32).pow(2)).list.sum().sqrt().alias('user_norm'),
        cat.list.n_unique().alias('ncat'), cat.list.eval(pl.element().mode().min()).list.first().alias('dominant'),
        *[(cat.list.count_matches(i)/length).alias(f'cat{i}') for i in range(1,54)],
        *[expr for i in range(1,6) for expr in [pl.col(f'f{i}').list.mean().alias(f'm{i}'),pl.col(f'f{i}').list.max().alias(f'max{i}'),pl.col(f'f{i}').list.std().alias(f'std{i}')]],
        *[pl.col('history__'+k).list.first().fill_null(0).alias(k) for k in ('event_type','event_source')]).collect()


def model(X,y,folds,train_mask):
    scores = np.zeros(len(X))
    for j in range(5):
        train = train_mask & (folds != j)
        held = (folds==j) | (~train_mask)
        params=dict(num_leaves=9,min_data_in_leaf=100,learning_rate=.045,num_threads=2,
                                 verbosity=-1, seed=752, objective='regression')
        booster = lgb.train(params,lgb.Dataset(X[train],label=y[train]),num_boost_round=90)
        scores[held] += booster.predict(X[held],num_threads=2)/np.where(train_mask[held],1,5)
    return scores


def experiment(val,test,y):
    masks = np.r_[np.zeros(len(val),int),np.ones(len(test),int)]
    all_f = pl.concat([val,test])
    clusters = all_f.select(pl.when(pl.col('user_id')==0).then(-pl.col('feed_id').cast(pl.Int64)-1)
                            .otherwise(pl.col('user_id').cast(pl.Int64)).hash(seed=971)).to_series().to_numpy()%5
    names = [x for x in all_f.columns if x not in ('timestamp','feed_id','user_id')]
    X = all_f.select(names).to_numpy().astype(float)
    held_y = np.r_[y,np.zeros(len(test))]
    predicted = model(X,held_y,clusters,masks==0)
    p = model(X,masks.astype(float),clusters,np.ones(len(masks),bool)).clip(.05,.95)
    weights = p[masks==0]/(1-p[masks==0])*len(val)/len(test)
    plain = float(y.mean()); expected = float(predicted[masks==1].mean()+np.average(y-predicted[masks==0],weights=weights))
    return dict(source=len(val),destination=len(test),observed_source_ndcg=plain,ndcg_using_destination_composition_doubly_robust=expected,
                composition_shift=expected-plain, density_weighted_ndcg=float(np.average(y,weights=weights)),
                outcome_regression_ndcg=float(predicted[masks==1].mean()),eff_source_feeds=float(weights.sum()**2/(weights@weights)),
                domain_auc=float((rankdata(p)[masks==1].mean()-(len(test)+1)/2)/len(val)),source_average_size=float(val['n'].mean()),destination_average_size=float(test['n'].mean()))


def main():
    val = features(VAL).filter(pl.col('timestamp')>FIT_END).sort('feed_id')
    test = features(TEST)
    ordered = test.group_by('timestamp').len().sort('timestamp').with_columns(pl.col('len').cum_sum().alias('cum'))
    cutoff = ordered.sort((pl.col('cum')-.30*len(test)).abs())['timestamp'][0]
    public = test.filter(pl.col('timestamp')<=cutoff)
    private = test.filter(pl.col('timestamp')>cutoff)
    scores = pl.read_parquet(GATE).sort('feed_id')
    assert scores['feed_id'].to_list()==val['feed_id'].to_list()
    result = dict(public_cutoff=int(cutoff),
                  pseudopublic=experiment(val,public,scores['temporal_gate'].to_numpy()),
                  pseudoprivate=experiment(val,private,scores['temporal_gate'].to_numpy()),
                  reported_public=.3715796696)
    print(result)
    (HERE/'transport.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
