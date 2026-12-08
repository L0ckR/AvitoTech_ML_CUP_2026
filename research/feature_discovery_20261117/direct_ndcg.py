"""Evaluate preregistered fixed reranking rules without fitting any model."""

import json
import os
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('POLARS_MAX_THREADS', '4')
import numpy as np
import polars as pl

from discover import HERE, NAMES, PREDICTIONS, RAW_VAL, SEED, TREE, digest, inference, raw, save_json


def ndcg(y, order):
    positive = int(y.sum())
    if positive == 0:
        return 1.0
    discount = 1 / np.log2(np.arange(len(y)) + 2)
    return float((y[order] * discount).sum() / discount[:positive].sum())


def holm(p):
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * (len(p)-np.arange(len(p)))))
    return adjusted


def paired_stats(delta, users):
    unique, reverse = np.unique(users, return_inverse=True)
    counts = np.bincount(reverse)
    sums = np.zeros((len(unique), delta.shape[1]), dtype=np.float64)
    np.add.at(sums, reverse, delta)
    effect = delta.mean(axis=0)
    rng = np.random.default_rng(SEED)
    bootstrap = []
    for _ in range(5000):
        draw = rng.integers(0, len(unique), len(unique))
        bootstrap.append(sums[draw].sum(axis=0) / counts[draw].sum())
    interval = np.quantile(bootstrap, [.025, .975], axis=0)
    extreme = np.zeros(delta.shape[1], dtype=np.int64)
    for start in range(0, 19999, 100):
        signs = rng.integers(0, 2, (min(100,19999-start),len(unique)), dtype=np.int8).astype(np.float64)*2-1
        null = signs @ sums / len(delta)
        extreme += (np.abs(null) >= np.abs(effect)[None]-1e-15).sum(axis=0)
    p = (1+extreme)/20000
    return effect, interval, p, holm(p), len(unique)


def main():
    protocol = json.loads((HERE/'protocol_direct_ndcg.json').read_text())
    predictions = pl.read_parquet(PREDICTIONS)
    trees = pl.read_parquet(TREE).select('feed_id','item_id',pl.col('ordinal').alias('tree'))
    frame = predictions.join(trees,on=['feed_id','item_id'],validate='1:1').sort('feed_id','item_id')
    histories = raw(RAW_VAL).join(frame.select('feed_id').unique(),on='feed_id',how='semi')
    metadata = {r['feed_id']:r for r in histories.select('feed_id','user_id','history__category_id','history__item_id__embedding_idx').iter_rows(named=True)}
    feeds=[]
    for part in frame.partition_by('feed_id',maintain_order=True):
        fid=part['feed_id'][0]
        r=metadata[fid]
        scores=part['score'].to_numpy().astype(np.float64)
        items=part['item_id'].to_numpy()
        order=np.lexsort((items,-scores))
        q10,q90=np.quantile(scores,[.1,.9])
        margin=(scores[order[0]]-scores[order[1]]) / max(q90-q10,1e-12) if len(scores)>1 else 1e9
        known=int((np.asarray(r['history__item_id__embedding_idx'])>=0).sum())
        cats=np.asarray(r['history__category_id'][:32])
        turnover=float(np.mean(cats[1:]!=cats[:-1])) if len(cats)>1 else 0
        user=r['user_id'] if r['user_id']>0 else -fid-1
        feeds.append({'feed_id':fid,'user_cluster':user,'tuning':part['tuning'][0],
                      'margin':margin,'known':known,'turnover':turnover,
                      'scores':scores,'items':items,'order':order,'tree':part['tree'].to_numpy(),
                      'target':part['target'].to_numpy()})
    thresholds={name:float(np.quantile([f[name] for f in feeds if f['tuning']],quantile))
                for name,quantile in [('margin',1/3),('known',1/3),('turnover',2/3)]}
    save_json(HERE/'direct_thresholds.json',{'thresholds':thresholds,'computed_without_labels':True,
                                           'protocol_sha256':digest(HERE/'protocol_direct_ndcg.json')})
    ids=[r['id'] for r in protocol['recipes']]
    results=[]
    for f in feeds:
        n=len(f['scores']);nn_rank=np.empty(n);nn_rank[f['order']]=np.arange(n,0,-1)
        tree_order=np.lexsort((f['items'],-f['tree']))
        tree_rank=np.empty(n);tree_rank[tree_order]=np.arange(n,0,-1)
        blend=.75*nn_rank+.25*tree_rank
        blended_order=np.lexsort((f['items'],-f['scores'],-blend))
        gates=[f['margin']<=thresholds['margin'],f['known']<=thresholds['known'],f['turnover']>=thresholds['turnover']]
        orders=[blended_order if gate else f['order'] for gate in gates]
        swapped=f['order'].copy();swaps=0
        gaps=np.diff(-f['scores'][f['order']])
        cutoff=float(np.quantile(gaps,.25)) if len(gaps) else 0
        for i in range(0,min(30,n)-1,2):
            a,b=swapped[i],swapped[i+1]
            if f['scores'][a]-f['scores'][b] <= cutoff and f['tree'][a] < f['tree'][b]:
                swapped[i],swapped[i+1]=b,a;swaps+=1
        orders.append(swapped)
        baseline=ndcg(f['target'],f['order'])
        row={'feed_id':f['feed_id'],'user_cluster':f['user_cluster'],'tuning':f['tuning'],'baseline':baseline}
        for name,order,gate in zip(ids,orders,[*gates,swaps>0]):
            row[name]=ndcg(f['target'],order)
            row[name+'_active']=bool(gate)
        results.append(row)
    table=pl.DataFrame(results)
    table.write_parquet(HERE/'direct_per_feed.parquet',compression='zstd')
    statistics=[]
    for split,mask in [('discovery_tune',True),('replication_late',False)]:
        part=table.filter(pl.col('tuning')==mask)
        scores=part.select(ids).to_numpy();base=part['baseline'].to_numpy()
        delta=scores-base[:,None]
        effect,ci,p,adjusted,clusters=paired_stats(delta,part['user_cluster'].to_numpy())
        for i,name in enumerate(ids):
            statistics.append({'recipe':name,'split':split,'feeds':part.height,'user_clusters':clusters,
                               'baseline_ndcg':float(base.mean()),'recipe_ndcg':float(scores[:,i].mean()),
                               'delta_ndcg':float(effect[i]),'ci95_low':float(ci[0,i]),'ci95_high':float(ci[1,i]),
                               'p_signflip':float(p[i]),'p_holm':float(adjusted[i]),
                               'active_feeds':int(part[name+'_active'].sum()),
                               'improved_feeds':int((delta[:,i]>0).sum()),'degraded_feeds':int((delta[:,i]<0).sum())})
    report={'state':'completed','protocol_sha256':digest(HERE/'protocol_direct_ndcg.json'),
            'source_sha256':digest(Path(__file__)),'no_models_trained':True,'thresholds':thresholds,
            'statistics':statistics,'statistically_supported_recipes':[],
            'limitations':protocol['limitations']}
    for name in ids:
        pair=[r for r in statistics if r['recipe']==name]
        if all(r['delta_ndcg']>0 and r['p_holm']<=.05 for r in pair):
            report['statistically_supported_recipes'].append(name)
    save_json(HERE/'direct_results.json',report)
    pl.DataFrame(statistics).write_csv(HERE/'direct_statistics.csv')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
