"""Replicate exact f2 equality of the same listing pair in later feeds from different known users."""
import json
from pathlib import Path
from collections import Counter

import numpy as np
import polars as pl
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..market.graph import ROSTER

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-equality-replication')
CUT=1789430400  # Sept 15 UTC
MOD=16
LOW,HIGH=np.float32(1/64),np.float32(63/64)
C=['feed_id','user_id','timestamp','category_id','item_id','f2']


def collect():
    WORK.mkdir(exist_ok=True)
    p=WORK/'items.parquet'
    if p.exists() and (WORK/'counts.parquet').exists():
        return pl.read_parquet(p),pl.read_parquet(WORK/'counts.parquet')
    files=sorted(json.loads(ROSTER.read_text()).values())
    parts=[]
    counts=[]
    for i,path in enumerate(files):
        lists=pl.read_parquet(path,columns=C).filter(pl.col('user_id')>0)
        flat=(lists.with_columns(pl.col('item_id').list.len().alias('n')).explode('item_id','f2','category_id')
              .with_columns(pl.col('f2').to_physical().alias('value')))
        local=flat.group_by('feed_id','value').len().rename({'len':'group_n'})
        source=(flat.filter(pl.col('timestamp')<CUT).select('feed_id','value').unique()
                .group_by('value').len().rename({'len':'number_feeds'}))
        counts.append(source)
        # Sample by listing identity only, constant across users/dates and independent of f2.
        proj=(flat.filter((pl.col('item_id')>0)&(pl.col('item_id').hash(seed=140331)%MOD==0))
              .join(local,on=['feed_id','value']).sort(['feed_id','item_id','f2'])
              .with_columns(pl.col('f2').n_unique().over('feed_id','item_id').alias('n_values'))
              .filter(pl.col('n_values')==1).unique(['feed_id','item_id'],keep='first')
              .select('feed_id','timestamp','user_id','n','item_id','category_id','value','group_n'))
        parts.append(proj)
    sampled=pl.concat(parts).sort('feed_id','item_id')
    count=pl.concat(counts).group_by('value').agg(pl.col('number_feeds').sum())
    sampled.write_parquet(p); count.write_parquet(WORK/'counts.parquet')
    return sampled,count


def pairs(d):
    keys=['feed_id','timestamp','user_id','n']
    bis=d.select('feed_id',*[pl.col(k).alias(k+'2') for k in ['item_id','category_id','value','group_n']])
    return (d.join(bis,on='feed_id').filter(pl.col('item_id')<pl.col('item_id2'))
            .select(*keys,'item_id','item_id2','category_id','category_id2','value','value2','group_n','group_n2'))


def measures(d):
    x=d.filter(pl.col('held_valid'))
    cat=x['same_cat'].to_numpy()
    return {'pairs':len(d),'unique_source_feeds':d['train_feed'].n_unique(),'unique_later_feeds':d['test_feed'].n_unique(),
            'later_both_interior':len(x),'equal_including_clips':float(d['held_all_equal'].mean() or 0),
            'equal_interior_pairs':int(x['held_equal'].sum()),
            'equality_given_interior':float(x['held_equal'].mean()) if len(x) else None,
            'new_f2_for_both':float(x['both_change'].mean()) if len(x) else None,
            'equal_after_both_change':float(v) if (v:=x.filter(pl.col('both_change'))['held_equal'].mean()) is not None else None}


def test(sampled,count):
    keys=['item_id','item_id2']
    first=sampled.filter(pl.col('timestamp')<CUT)
    late=sampled.filter(pl.col('timestamp')>=CUT)
    initial=(pairs(first).filter(pl.col('value').is_between(LOW,HIGH,closed='none')&pl.col('value2').is_between(LOW,HIGH,closed='none'))
             .sort('timestamp','feed_id').unique(keys,keep='first',maintain_order=True)
             .select(*keys,pl.col('feed_id').alias('train_feed'),pl.col('user_id').alias('u_train'),
                     pl.col('n').alias('train_n'),'value','value2','group_n','group_n2'))
    print('Discovery pairs',len(initial),flush=True)
    old=pairs(late).join(initial,on=keys,how='semi')
    # Earliest possible later different buyer, one vote per unique unordered listing pair.
    held=(old.select(*keys,pl.col('user_id').alias('u_test'),pl.col('feed_id').alias('test_feed'),
                     'timestamp',pl.col('n').alias('test_n'),'category_id','category_id2',
                     pl.col('value').alias('after'),pl.col('value2').alias('after2'))
          .join(initial,on=keys).filter(pl.col('u_test')!=pl.col('u_train')).sort('timestamp','test_feed')
          .unique(keys,keep='first',maintain_order=True).join(count,on='value')
          .with_columns((pl.col('value')==pl.col('value2')).alias('prior_equal'),
              (pl.col('category_id')==pl.col('category_id2')).alias('same_cat'),
              (pl.col('after')==pl.col('after2')).alias('held_all_equal'),
              (pl.col('after').is_between(LOW,HIGH,closed='none')&pl.col('after2').is_between(LOW,HIGH,closed='none')).alias('held_valid'),
              ((pl.col('after')!=pl.col('value'))&(pl.col('after2')!=pl.col('value2'))).alias('both_change'))
          .with_columns((pl.col('held_valid')&pl.col('held_all_equal')).alias('held_equal')))
    held.write_parquet(WORK/'recurrences.parquet')
    out={'mode':'unordered listing pair seen both periods; first disjoint later known buyer; hash sampled IDs',
         'sample_mod':MOD, 'cut':CUT,'source_distinct_pairs':len(initial),'repeated_pairs':len(held),
         'early_known_feeds_sample':first['feed_id'].n_unique(),'later_known_feeds_sample':late['feed_id'].n_unique(),
         'all_repeats':measures(held),'groups':{}}
    for name,expr in [('equal',pl.col('prior_equal')),('unequal',~pl.col('prior_equal')),
                    ('equal_first_group_2_to_4',pl.col('prior_equal')&(pl.col('group_n')<=4)),
                    ('equal_first_group_5_to_16',pl.col('prior_equal')&pl.col('group_n').is_between(5,16)),
                    ('equal_first_group_gt_16',pl.col('prior_equal')&(pl.col('group_n')>16)),
                    ('equal_unique_source_value',pl.col('prior_equal')&(pl.col('number_feeds')==1)),
                    ('equal_first_value_at_most_3_feeds',pl.col('prior_equal')&(pl.col('number_feeds')<=3)),
                    ('equal_small_group_rare_value',pl.col('prior_equal')&(pl.col('number_feeds')<=3)&(pl.col('group_n')<=4)),
                    ('prior_unequal_but_close',(~pl.col('prior_equal'))&((pl.col('value')-pl.col('value2')).abs()<.001))]:
        d=held.filter(expr)
        out['groups'][name]={'overall':measures(d),'same_category':measures(d.filter(pl.col('same_cat'))),
                             'cross_category':measures(d.filter(~pl.col('same_cat')))}
    (HERE/'replication.json').write_text(json.dumps(out,indent=2)+'\n')
    print({k:x['overall'] for k,x in out['groups'].items() if k in ('equal','unequal','equal_small_group_rare_value')},flush=True)


if __name__=='__main__':
    data,count=collect()
    test(data,count)
