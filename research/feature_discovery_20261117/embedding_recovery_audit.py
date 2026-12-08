"""Audit past-train recovery coverage for missing embeddings, without targets."""

import numpy as np
import polars as pl

from discover import HERE, RAW_TRAIN, RAW_VAL, RAW_TEST, embeddings, save_json


def mapping(root, prefix):
    a=prefix+'item_id';b=prefix+'item_id__embedding_idx'
    return pl.scan_parquet(sorted((root/'impressions').glob('*.parquet'))).select(a,b).explode(a,b).select(
        pl.col(a).alias('item_id'),pl.col(b).alias('index')).filter(pl.col('item_id')>0).collect()


def main():
    known=pl.concat([mapping(RAW_TRAIN,''),mapping(RAW_TRAIN,'history__')]).filter(pl.col('index')>=0)
    inconsistent=known.group_by('item_id').agg(pl.col('index').n_unique().alias('n')).filter(pl.col('n')>1).height
    assert inconsistent==0
    known=known.unique('item_id').rename({'index':'train_index'})
    report={'purpose':'Coverage and representation audit only; no labels, training, or ranking claim',
            'past_source':'16 production shards before val/test','train_known_item_count':known.height,
            'inconsistent_item_embedding_mappings':inconsistent,'splits':{}}
    train_embeddings=embeddings(RAW_TRAIN)
    rng=np.random.default_rng(20261117)
    for name,root in [('val',RAW_VAL),('test',RAW_TEST)]:
        hist=mapping(root,'history__')
        joined=hist.join(known,on='item_id',how='left',validate='m:1')
        missing=joined.filter(pl.col('index')<0)
        recoverable=missing.filter(pl.col('train_index').is_not_null())
        shared=joined.filter((pl.col('index')>=0)&pl.col('train_index').is_not_null()).unique('item_id')
        sample=shared[rng.choice(shared.height,min(2048,shared.height),replace=False)]
        split_embeddings=embeddings(root)
        before=np.asarray(train_embeddings[sample['train_index'].to_numpy()],dtype=np.float64)
        after=np.asarray(split_embeddings[sample['index'].to_numpy()],dtype=np.float64)
        cosine=np.sum(before*after,axis=1)/np.maximum(np.linalg.norm(before,axis=1)*np.linalg.norm(after,axis=1),1e-8)
        report['splits'][name]={'total_history_events':hist.height,'missing_events':missing.height,
              'recoverable_missing_events':recoverable.height,
              'recoverable_fraction_of_missing':recoverable.height/missing.height,
              'recoverable_fraction_of_all_history':recoverable.height/hist.height,
              'recoverable_unique_items':recoverable['item_id'].n_unique(),
              'known_shared_vector_sample':sample.height,'sample_exact_vector_fraction':float(np.mean(np.all(before==after,axis=1))),
              'sample_mean_cosine':float(cosine.mean()),'sample_min_cosine':float(cosine.min())}
        print(name,report['splits'][name],flush=True)
    save_json(HERE/'embedding_recovery_audit.json',report)


if __name__=='__main__':main()
