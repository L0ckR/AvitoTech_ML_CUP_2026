"""Identify observed centered triples and matched ordinary negatives using all official train shards."""
import json
from pathlib import Path
from collections import Counter

import numpy as np
import polars as pl
from ..market.graph import RAW_VAL
from ..choice_expert.data import HIST,meta_arrays,write
from ..organic_choices.data import CUT

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-bracketed-choices')
INVENTORY=Path('/tmp/avito-prospective-choices/inventory.json')
COLUMNS=['item_id','item_id__embedding_idx','category_id','pos','target','f2']
IDS=['item_id','item_id__embedding_idx','pos','f2']


def tagged(frame,role):
    return frame.select('feed_id','category_id',*[pl.col(k).alias(role+'_'+k) for k in IDS])


def extract(path,forbidden,count):
    source=(pl.scan_parquet(path).select('feed_id','user_id','timestamp',*COLUMNS)
          .filter((pl.col('user_id')>0)&~pl.col('user_id').is_in(forbidden.implode()))
          .filter(pl.col('target').list.sum()>=2)
          .with_columns(pl.col('pos').list.max().alias('maxpos'),pl.col('item_id').list.len().alias('size')).collect())
    count['known_eligible_multi_positive_feeds']+=len(source)
    d=(source.explode(COLUMNS)
       .with_columns(pl.col('pos').filter(pl.col('target')>0).max().over('feed_id').alias('last_positive'))
       .filter((pl.col('item_id')>0)&(pl.col('item_id__embedding_idx')>=0)&(pl.col('category_id')>0))
       .filter((pl.len().over('feed_id','item_id')==1)&(pl.len().over('feed_id','pos')==1))
       .filter((pl.col('pos')>=2)&(pl.col('maxpos')-pl.col('pos')>=4)))
    anchors=d.filter(pl.col('target')>0)
    negatives=d.filter(pl.col('target')==0)
    pairs=(tagged(anchors,'p').join(tagged(anchors,'r'),on=['feed_id','category_id'])
           .with_columns((pl.col('r_pos')-pl.col('p_pos')).alias('total_gap'))
           .filter(pl.col('total_gap').is_between(2,16)&(pl.col('p_item_id__embedding_idx')!=pl.col('r_item_id__embedding_idx'))))
    count['short_same_category_positive_pairs']+=len(pairs)
    q=tagged(negatives,'q')
    middle=(pairs.filter(pl.col('total_gap')%2==0).with_columns(((pl.col('r_pos')+pl.col('p_pos'))//2).alias('q_pos'))
            .join(q,on=['feed_id','category_id','q_pos'])
            .filter((pl.col('q_item_id__embedding_idx')!=pl.col('p_item_id__embedding_idx'))&
                    (pl.col('q_item_id__embedding_idx')!=pl.col('r_item_id__embedding_idx')))
            .join(d.select('feed_id','user_id','timestamp','maxpos','size','last_positive').unique('feed_id'),on='feed_id'))
    count['exact_centered_triples']+=len(middle);count['feeds_with_exact_centered_triple']+=middle['feed_id'].n_unique()
    count['triple_has_deeper_positive']+=(middle['last_positive']>middle['r_pos']).sum()
    # True exact-match f2 relationships are diagnostic only. Exclude clipped/fallback ties at zero and one.
    middle=middle.with_columns(((pl.col('p_f2')==pl.col('q_f2'))&(pl.col('p_f2')==pl.col('r_f2'))&
            (pl.col('p_f2')>.02)&(pl.col('p_f2')<.98)).fill_null(False).alias('f2_group'))
    count['triples_equal_internal_f2']+=int(middle['f2_group'].sum())
    # Pick a control outside both positives, matched on distance to the nearer positive within two positions.
    base=middle.join(tagged(negatives,'out'),on=['feed_id','category_id'])
    near=pl.min_horizontal((pl.col('out_pos')-pl.col('r_pos')).abs(),(pl.col('out_pos')-pl.col('p_pos')).abs())
    same_idx=pl.any_horizontal(*[pl.col('out_item_id__embedding_idx')==pl.col(k+'_item_id__embedding_idx') for k in ('p','r','q')])
    base=(base.filter(((pl.col('out_pos')<pl.col('p_pos'))|(pl.col('out_pos')>pl.col('r_pos')))&~same_idx)
        .with_columns((near-pl.col('total_gap')//2).abs().alias('distance_error'))
        .filter(pl.col('distance_error')<=2)
        .with_columns((pl.col('out_pos')<pl.col('p_pos')).alias('left_of_pair'),
            (pl.col('feed_id').hash(seed=732977)%2==0).alias('preferred_left'),
            ((pl.col('out_f2')==pl.col('p_f2'))&(pl.col('out_f2')==pl.col('r_f2'))&
              (pl.col('out_f2')>.02)&(pl.col('out_f2')<.98)).fill_null(False).alias('external_f2')))
    base=base.with_columns((pl.col('left_of_pair')!=pl.col('preferred_left')).alias('side_error'),
              (pl.col('f2_group')!=pl.col('external_f2')).alias('f2_error'),
              pl.struct('feed_id','p_item_id','r_item_id').hash(seed=331657).alias('sort_key'))
    options=(base.sort('sort_key','side_error','distance_error','f2_error','out_item_id')
             .unique(['feed_id','p_pos','r_pos'],keep='first',maintain_order=True))
    count['triples_with_ordinary_control']+=len(options); count['different_feeds_with_control']+=options['feed_id'].n_unique()
    # One vote per original feed, deterministic and independent of source scores and future data.
    return options.unique('feed_id',keep='first',maintain_order=True).select(
        'feed_id','user_id','timestamp','size','maxpos','last_positive','category_id','f2_group','external_f2','distance_error',
        *[k+'_'+f for k in ('p','q','r','out') for f in ('pos','item_id','item_id__embedding_idx')])


def stage():
    WORK.mkdir(exist_ok=True)
    paths=sorted(json.loads(INVENTORY.read_text()).values())
    val=pl.scan_parquet(str(RAW_VAL/'impressions/*.parquet')).select('user_id','timestamp').collect()
    excluded=val.filter(pl.col('user_id')>0)['user_id'].unique()
    count=Counter(); rows=[]
    for j,path in enumerate(paths):
        rows.append(extract(path,excluded,count))
        if (j+1)%32==0:
            marker={'shards':j+1,**dict(count)}
            (WORK/'stage-progress.json').write_text(json.dumps(marker)+'\n');print(marker,flush=True)
    allfeeds=pl.concat(rows).sort('user_id','timestamp','feed_id')
    table=allfeeds.unique('user_id',keep='first',maintain_order=True).sort('feed_id')
    assert table['user_id'].n_unique()==len(table) and table['feed_id'].n_unique()==len(table)
    assert table['timestamp'].max()<val['timestamp'].min()
    table.write_parquet(WORK/'triples.parquet')
    # Actual label changes for the very same negative listing in another buyer's bracket, on a later date.
    positives=(pl.concat([allfeeds.select('feed_id','user_id','timestamp',pl.col(k+'_item_id').alias('item')) for k in ('p','r')])
               .group_by('item').agg(pl.col('user_id').n_unique().alias('positive_buyers'),pl.col('timestamp').min().alias('first_win')))
    role=table.join(positives,left_on='q_item_id',right_on='item',how='left')
    count['center_id_positive_for_other_earlier_buyer']=role.filter((pl.col('positive_buyers')>=2)&(pl.col('first_win')<pl.col('timestamp'))).height
    count['center_id_seen_as_positive_elsewhere']=role['positive_buyers'].is_not_null().sum()
    count['one_observation_per_buyer']=len(table)
    count['source_shards']=len(paths)
    gate=table['timestamp'].to_numpy()>=CUT
    stats={}
    for name,sel in (('train',~gate),('held',gate)):
        z=table.filter(pl.Series(sel));size=len(z);gap=(z['r_pos']-z['p_pos']).to_numpy()//2
        stats[name]={'feeds':size,'deeper_positive':int((z['last_positive']>z['r_pos']).sum()),
            'same_f2':int(z['f2_group'].sum()),'matched_ordinary_f2_status':int((z['f2_group']==z['external_f2']).sum()),
            'outside_to_the_left':int((z['out_pos']<z['p_pos']).sum()),'gap_counts':np.bincount(gap,minlength=9).tolist(),
            'median_size':float(np.median(z['size'])),'median_middle_position':float(np.median(z['q_pos']))}
    report={'population':dict(count),'splits':stats}
    (HERE/'source-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)


def pack():
    paths=sorted(json.loads(INVENTORY.read_text()).values())
    t=pl.read_parquet(WORK/'triples.parquet').sort('feed_id')
    data={}; parts=[]
    for path in paths:
        df=(pl.scan_parquet(path).select('feed_id','timestamp','user_id','user_embedding',*HIST)
              .filter(pl.col('feed_id').is_in(t['feed_id'].implode())).sort('feed_id').collect())
        if len(df):parts.append(meta_arrays(df))
    order=np.argsort(np.concatenate([x['feed'] for x in parts]))
    for k in parts[0]:data[k]=np.concatenate([x[k] for x in parts])[order]
    assert np.array_equal(data['feed'],t['feed_id'].to_numpy()) and np.array_equal(data['uid'],t['user_id'].to_numpy())
    data['idx']=t.select(*[k+'_item_id__embedding_idx' for k in ('p','q','r','out')]).to_numpy().astype('i4')
    data['cat']=t['category_id'].to_numpy().astype('i4');data['held']=t['timestamp'].to_numpy()>=CUT
    data['deep']=t['last_positive'].to_numpy()>t['r_pos'].to_numpy();data['equal_f2']=t['f2_group'].to_numpy()
    data['gap']=(t['r_pos'].to_numpy()-t['p_pos'].to_numpy())//2
    write(WORK/'train.npz',data)


if __name__=='__main__':
    if not (WORK/'triples.parquet').exists():stage()
    pack()
