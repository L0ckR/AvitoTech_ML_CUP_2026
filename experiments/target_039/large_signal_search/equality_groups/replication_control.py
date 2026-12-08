"""Exact chance of equal later measurements conditional on the same feed and two categories."""
import json
import numpy as np
import polars as pl
from .replication import HERE, WORK, ROSTER,LOW,HIGH


def main():
    pairs=pl.read_parquet(WORK/'recurrences.parquet').filter(pl.col('held_valid'))
    ids=pairs['test_feed'].unique()
    q=['test_feed','category_id','category_id2']
    groups=pairs.select(q).unique()
    cnt=[]
    for p in json.loads(ROSTER.read_text()).values():
        d=(pl.scan_parquet(p).filter(pl.col('feed_id').is_in(ids.implode())).select('feed_id','item_id','category_id','f2')
           .explode('item_id','category_id','f2').filter(pl.col('item_id')>0).collect()
           .with_columns(pl.col('f2').n_unique().over('feed_id','item_id').alias('n_values'))
           .filter((pl.col('n_values')==1)&pl.col('f2').is_between(LOW,HIGH,closed='none'))
           .unique(['feed_id','item_id']).group_by('feed_id','category_id','f2').len()
           .rename({'feed_id':'test_feed','len':'m'}))
        cnt.append(d)
    cnt=pl.concat(cnt)
    n=cnt.group_by('test_feed','category_id').agg(pl.col('m').sum().alias('n'))
    cross=(groups.join(cnt,on=['test_feed','category_id'])
           .join(cnt.rename({'category_id':'category_id2','m':'m2'}),on=['test_feed','category_id2','f2'])
           .with_columns((pl.col('m').cast(pl.Int64)*(pl.col('m2')-(pl.col('category_id')==pl.col('category_id2')).cast(pl.UInt32))).alias('dot'))
           .group_by(q).agg(pl.col('dot').sum()))
    expected=(groups.join(n,on=['test_feed','category_id'])
              .join(n.rename({'category_id':'category_id2','n':'n2'}),on=['test_feed','category_id2'])
              .join(cross,on=q,how='left').with_columns(
                 (pl.col('dot').fill_null(0)/(pl.col('n')*(pl.col('n2')-(pl.col('category_id')==pl.col('category_id2')).cast(pl.UInt32)))).alias('expected')))
    d=pairs.join(expected,on=q,validate='m:1')
    assert len(d)==len(pairs) and d['expected'].is_finite().all()
    out={}
    for a,condition in [('prior_equal',pl.col('prior_equal')),('prior_unequal',~pl.col('prior_equal')),
                        ('precise_small_rare',pl.col('prior_equal')&(pl.col('group_n')<=4)&(pl.col('number_feeds')<=3))]:
        out[a]={}
        for name,mask in [('all',pl.lit(True)),('same_cat',pl.col('same_cat')),('cross_cat',~pl.col('same_cat')),
                          ('informative_expected_below_half',pl.col('expected')<.5)]:
            e=d.filter(condition&mask)
            out[a][name]={'rows':len(e),'actual':e['held_equal'].mean(),'expected_if_later_values_permuted_within_category':e['expected'].mean()}
    # Further compare prior equality vs inequality within matched groups of pair category, old f2, slate sizes and group fraction.
    bands=['cat_lo','cat_hi','f2_bin','source_length','target_length','source_group']
    d=d.with_columns(pl.min_horizontal('category_id','category_id2').alias('cat_lo'),
                     pl.max_horizontal('category_id','category_id2').alias('cat_hi'),
                     (pl.col('value')*10).cast(pl.Int16).alias('f2_bin'),
                     (pl.col('train_n')//40).clip(0,6).alias('source_length'),
                     (pl.col('test_n')//40).clip(0,6).alias('target_length'),
                     (4*pl.col('group_n')/pl.col('train_n')).floor().alias('source_group'))
    vals=[]
    for flag in [True,False]:
        v=d.filter(pl.col('prior_equal')==flag).group_by(bands).agg(pl.len().alias('n'+str(flag)),
                        pl.col('held_equal').mean().alias('r'+str(flag)))
        vals.append(v)
    v=vals[0].join(vals[1],on=bands)
    weights=np.minimum(v['nTrue'],v['nFalse']).to_numpy()
    out['matched_initial_positive_and_negative_edges']={'overlapping_strata':len(v),'matched_pairs_per_arm':int(weights.sum()),
        'rate_given_prior_equality':float(np.average(v['rTrue'],weights=weights)),
        'rate_given_prior_inequality':float(np.average(v['rFalse'],weights=weights)),
        'strata':'unordered categories, original f2 decile, both slate lengths in steps of 40 and original group fraction quartile'}
    (HERE/'replication_control.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['prior_equal'],out['matched_initial_positive_and_negative_edges'],flush=True)


if __name__=='__main__':
    main()
