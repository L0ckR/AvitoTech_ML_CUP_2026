"""Audit cross-day choices when both offered listing IDs and position constraints match."""
from pathlib import Path
import json
import polars as pl
import numpy as np
WORK=Path('/tmp/avito-reversed-full/choices')
OUT=Path(__file__).with_name('exact_ids.json')
with np.load('/tmp/avito-market-calendar/source.npz') as z:
 f=z['feed_id']; ht=z['h'];ut=z['user_id'];ts=z['timestamp']
assert len(f)==len(np.unique(f))==len(np.unique(ut))
sv=np.full(int(f.max())+1,-1,'i1');sv[f]=ht
idmap=np.full(int(f.max())+1,-1,'i4');idmap[f]=ut
timemap=np.full(int(f.max())+1,-1,'i4');timemap[f]=ts
spec={'any_same_order':[], 'same_exact_positions':['top_pos','bottom_pos'],
     'same_exact_positions_and_profile_cohort':['top_pos','bottom_pos','h'],
     'same_exact_positions_and_profile_hour':['top_pos','bottom_pos','h','hour'],
     'same_exact_positions_profile_hour_length_bin':['top_pos','bottom_pos','h','hour','szbin'],
     'same_exact_positions_profile_hour_exact_length':['top_pos','bottom_pos','h','hour','size'],
     'same_5_position_bins_profile_hour_length_bin':['dep1','dep2','h','hour','szbin']}
tot={name:{k:0 for k in ('distinct_item_pairs','common_exact_contexts','weekend_weekday_observation_pairs','same_winner','different_winner','weekend_choose_lower_numeric_id_and_weekday_higher','weekend_choose_higher_numeric_id_and_weekday_lower')} for name in spec}
total,coverage=0,0
paths=str(WORK/'*.parquet')
for b in range(24):
 p=(pl.scan_parquet(paths).filter((pl.col('bucket')==b)&(pl.col('reached')>=pl.col('bottom_pos')))
    .select('key','a_before','a_won','top_pos','bottom_pos','size','feed_id','user_id','timestamp','category_id').collect(engine='streaming'))
 total+=len(p)
 f=p['feed_id'].to_numpy()
 safe=f.clip(0,len(sv)-1)
 ok=(f<len(sv))&(sv[safe]>=0)
 p=p.filter(pl.Series(ok));f=f[ok]
 assert np.array_equal(p['user_id'].to_numpy(),idmap[f]) and np.array_equal(p['timestamp'].to_numpy(),timemap[f])
 mt=p['timestamp'].to_numpy().astype('i8')+10800;size=p['size'].to_numpy()
 p=p.with_columns(pl.Series('h',sv[f]),pl.Series('weekend',((mt//86400+3)%7)>=5),
       pl.Series('hour',(mt//3600%24).astype('i1')),pl.Series('szbin',np.digitize(size,[8,16,32,51,81,120,181,251]).astype('i1')),
       (pl.col('top_pos')//5).alias('dep1'),(pl.col('bottom_pos')//5).alias('dep2'))
 coverage+=len(p)
 base=['key','category_id','a_before'];wk=pl.col('weekend');win=pl.col('a_won')
 common=p.group_by(base).agg(wk.any().alias('sat'),(~wk).any().alias('work')).filter(pl.col('sat')&pl.col('work')).select(base)
 p=p.join(common,on=base,how='semi')
 for name,cols in spec.items():
  g=(p.group_by(base+cols).agg((wk&win).sum().cast(pl.Int64).alias('wa'),(wk&~win).sum().cast(pl.Int64).alias('wb'),
     (~wk&win).sum().cast(pl.Int64).alias('da'),(~wk&~win).sum().cast(pl.Int64).alias('db')).filter((pl.col('wa')+pl.col('wb')>0)&(pl.col('da')+pl.col('db')>0)))
  v=tot[name];v['distinct_item_pairs']+=g['key'].n_unique();v['common_exact_contexts']+=len(g)
  wa,wb,da,db=(g[k].to_numpy() for k in ('wa','wb','da','db'))
  v['weekend_weekday_observation_pairs']+=int((wa+wb)@(da+db));v['same_winner']+=int(wa@da+wb@db);v['different_winner']+=int(wa@db+wb@da)
  v['weekend_choose_lower_numeric_id_and_weekday_higher']+=int(wa@db)
  v['weekend_choose_higher_numeric_id_and_weekday_lower']+=int(wb@da)
 print(b,len(p),tot['same_exact_positions_and_profile_hour']['weekend_weekday_observation_pairs'],flush=True)
raw={'cached_dataset':str(WORK),'cached_source_snapshots':'/tmp/avito-market-calendar/source.npz','source_files':len(list(WORK.glob('*.parquet'))),'conditions':'Same two distinct item IDs of one category, same order, different known buyers. Both away from bottom four production positions, one observed positive and one observed negative in each slate; both observed slots at or above deepest observed positive. Weekends by Moscow date. Each known buyer contributes one source slate. No raw production shard reads. Counts are within these ready-made decisive comparisons, not all binary exposures.',
'profile_definition':'Most recent observed history category in {13,2,3,50,6,10}, pooled other, or missing (8 cohorts). This is comparable coarse observed profile, not the same personal buyer or embedding.',
'cartesian_definition':'Each weekend-day observation paired to each weekday observation in precisely the same defined cell, only within one exact item pair and order. Multiple comparisons can reuse source observations. Numeric lower/higher item ID is arbitrary.',
'count_matching_choices_after_visibility':total,'count_matching_choices_in_market_calendar_source':coverage,'strata':tot}
for z in tot.values(): assert z['same_winner']+z['different_winner']==z['weekend_weekday_observation_pairs']
OUT.write_text(json.dumps(raw,indent=2)+'\n')
print(json.dumps(tot,indent=2),flush=True)
