"""Check structural data claims and past-data coverage without target access."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from discover import HERE, RAW_TRAIN, RAW_VAL, RAW_TEST, digest, inference, save_json
from direct_ndcg import holm


def read(root):
    return pl.read_parquet(sorted((root/'impressions').glob('*.parquet')),columns=[
        'feed_id','user_id','timestamp','item_id','history__item_id','history__category_id',
        'history__event_type','history__event_source','history__item_id__embedding_idx'])


def main():
    train=read(RAW_TRAIN)
    known_users=train.filter(pl.col('user_id')>0)['user_id'].unique().to_numpy()
    known_items=train.select(pl.col('item_id').explode()).filter(pl.col('item_id')>0)['item_id'].unique().to_numpy()
    known_history=train.select(pl.col('history__item_id').explode()).filter(pl.col('history__item_id')>0)['history__item_id'].unique().to_numpy()
    known_any=np.union1d(known_items,known_history)
    report={'targets_read':False,'train_shards':16,'train_feeds':train.height,'populations':{},'missingness_tests':[]}
    for name,root in [('val',RAW_VAL),('test',RAW_TEST)]:
        data=read(root)
        repeat_candidates=0;contrasts=[[],[]];clusters=[[],[]]
        for row in data.iter_rows(named=True):
            ids=np.asarray(row['item_id']);hist=np.asarray(row['history__item_id'])
            repeat_candidates+=int(np.isin(ids[ids>0],hist[hist>0]).sum())
            missing=np.asarray(row['history__item_id__embedding_idx'])<0
            source=np.asarray(row['history__event_source'])
            types=np.asarray(row['history__event_type'])
            for i,mask in enumerate([source==0,types==1]):
                if mask.any() and (~mask).any():
                    contrasts[i].append(float(missing[mask].mean()-missing[~mask].mean()))
                    clusters[i].append(row['user_id'] if row['user_id']>0 else -row['feed_id']-1)
        h=data.select('history__event_type','history__event_source','history__item_id__embedding_idx').explode(
            'history__event_type','history__event_source','history__item_id__embedding_idx').drop_nulls()
        h=h.with_columns((pl.col('history__item_id__embedding_idx')<0).alias('missing'))
        bysource=h.group_by('history__event_source').agg(pl.len().alias('events'),pl.col('missing').mean().alias('missing_rate')).sort('history__event_source')
        bytype=h.group_by('history__event_type').agg(pl.len().alias('events'),pl.col('missing').mean().alias('missing_rate')).sort('history__event_type')
        candidates=data.select(pl.col('item_id').explode())['item_id'].to_numpy()
        lengths=data['history__item_id'].list.len().to_numpy()
        report['populations'][name]={'feeds':data.height,'candidates':len(candidates),
          'all_timestamps_multiple128':bool((data['timestamp']%128==0).all()),
          'missing_user_feeds':int((data['user_id']==0).sum()),'candidate_history_exact_matches':repeat_candidates,
          'history_events':h.height,'history_missing_embedding_fraction':float(h['missing'].mean()),
          'history_length_median':float(np.median(lengths)),
          'candidate_seen_in_train_impressions_fraction':float(np.isin(candidates,known_items).mean()),
          'candidate_seen_in_train_histories_fraction':float(np.isin(candidates,known_history).mean()),
          'candidate_seen_anywhere_in_train_fraction':float(np.isin(candidates,known_any).mean()),
          'feed_known_user_seen_in_train_fraction':float(np.isin(data['user_id'].to_numpy(),known_users).mean()),
          'missingness_by_source':bysource.to_dicts(),'missingness_by_type':bytype.to_dicts()}
        temporary=[]
        for key,values,users in zip(['source0_minus_known_source','type1_minus_other_types'],contrasts,clusters):
            effect,ci,p,_,n=inference(np.array(values)[:,None],np.array(users))
            temporary.append({'population':name,'contrast':key,'feeds':len(values),'user_clusters':n,
              'effect_missing_rate':float(effect[0]),'ci95_low':float(ci[0,0]),'ci95_high':float(ci[1,0]),'p_signflip':float(p[0])})
        adjusted=holm(np.array([r['p_signflip'] for r in temporary]))
        for r,p in zip(temporary,adjusted):r['p_holm']=float(p)
        report['missingness_tests'].extend(temporary)
        print(json.dumps({'population':name,'repeat_candidates':repeat_candidates,'missing_rate':report['populations'][name]['history_missing_embedding_fraction'],'missingness_tests':temporary}),flush=True)
    report['protocol_sha256']=digest(HERE/'protocol_missingness.json')
    save_json(HERE/'data_inventory.json',report)


if __name__=='__main__':main()
