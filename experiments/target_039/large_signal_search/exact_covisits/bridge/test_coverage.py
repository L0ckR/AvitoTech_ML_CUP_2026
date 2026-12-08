"""Count exact, two-distinct-item witnesses from strictly older official validation histories."""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest
from ..release.features import HIST, ID, KEY, OUT as OLD_BANK, TEMPLATE, TEST, VAL
from ..recent.data import WORK as RECENT_BANK

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-exact-bridge')
KEYS = [KEY,ID]
SEED = 912471
SOURCE_COLUMNS = [KEY,'user_id','timestamp',HIST]


def distinct_history(frame):
    return (frame.select(KEY,pl.col(HIST).list.unique().alias('item'))
            .explode('item').filter(pl.col('item')>0))


def locate(query, donors):
    # Each donor document is one snapshot. Edges from two snapshots of a single buyer
    # are not combined, even if that buyer occurs multiple times.
    donors = donors.filter(pl.col('user_id')>0)
    donor_edge = distinct_history(donors).rename({KEY:'doc'})
    donor_meta = donors.select(pl.col(KEY).alias('doc'),pl.col('user_id').alias('du'),pl.col('timestamp').alias('dt'))
    qmeta = query.select(KEY,'user_id','timestamp')
    qhist = distinct_history(query)
    slate = query.select(KEY,ID).explode(ID)
    equality = (qhist.join(donor_edge,on='item',how='inner')
                .group_by(KEY,'doc').agg(pl.len().alias('shared_distinct'))
                .join(donor_meta,on='doc',how='inner',validate='m:1').join(qmeta,on=KEY,how='inner',validate='m:1')
                .filter(pl.col('dt')<pl.col('timestamp'))
                .select(KEY,'doc','shared_distinct',(pl.col('du')==pl.col('user_id')).alias('self')))
    # Within (query, donor, candidate), remove the candidate itself from the match
    # count if it is already among the query's past events.
    history_flag = qhist.rename({'item':ID}).with_columns(pl.lit(True).alias('in_current'))
    candidates = (slate.join(donor_edge,left_on=ID,right_on='item',how='inner')
                  .join(equality,on=[KEY,'doc'],how='inner',validate='m:1')
                  .join(history_flag,on=KEYS,how='left',validate='m:1')
                  .with_columns((pl.col('shared_distinct')>pl.col('in_current').fill_null(False).cast(pl.UInt32)).alias('genuine'))
                  .group_by(KEYS).agg((pl.col('genuine')&~pl.col('self')).any().alias('val_witness'),
                        pl.col('genuine').any().alias('with_self'),(~pl.col('self')).any().alias('one_shared_enough')))
    return (slate.join(candidates,on=KEYS,how='left',validate='1:1')
            .with_columns(pl.col('val_witness','with_self','one_shared_enough').fill_null(False)).sort(KEYS))


def replay(query,donors,flags):
    # Independent direct set intersection in raw donor lists. Deliberately include rare
    # positive and self-only cases in addition to uniformly drawn complete test feeds.
    rng = np.random.default_rng(SEED)
    rare = np.array(flags.filter(pl.col('with_self')&~pl.col('val_witness'))[KEY].unique())
    only = np.array(flags.filter(pl.col('added'))[KEY].unique())
    allfeeds = query[KEY].to_numpy()
    ids = np.unique(np.r_[rng.choice(allfeeds,100,replace=False),
                 rng.choice(only,min(40,len(only)),replace=False),rng.choice(rare,min(100,len(rare)),replace=False)])
    chosen = query.filter(pl.col(KEY).is_in(pl.Series(ids).implode()))
    requested = {i for row in chosen[ID] for i in row if i>0}
    doc_query = {}
    for feed,uid,ts,h in donors.select(SOURCE_COLUMNS).iter_rows():
        if not uid or uid<0:
            continue
        events = {i for i in h if i and i>0}
        for i in events&requested:
            doc_query.setdefault(i,[]).append((uid,ts,events))
    sample = flags.filter(pl.col(KEY).is_in(pl.Series(ids).implode())).sort(KEYS)
    computed = {}
    for feed,owner,ts,h,items in chosen.select(*SOURCE_COLUMNS,ID).iter_rows():
        history = {i for i in h if i and i>0}
        for item in items:
            foreign = any_uid = single_id = False
            for uid,dt,events in doc_query.get(item,()):
                if dt>=ts:
                    continue
                shared = history&events
                if not shared:
                    continue
                single_id |= uid!=owner
                shared.discard(item)
                if shared:
                    any_uid = True
                    foreign |= uid!=owner
            computed[(feed,item)] = (foreign,any_uid,single_id)
    actual = sample.select('val_witness','with_self','one_shared_enough').to_numpy()
    check = np.array([computed[k] for k in sample.select(KEYS).iter_rows()],dtype=bool)
    np.testing.assert_array_equal(actual,check)
    return {'feeds':len(ids),'candidate_rows':len(check),'witnessed':int(check[:,0].sum()),
            'own_uid_only':int((check[:,1]&~check[:,0]).sum()),'mismatches':int((actual!=check).sum()),'seed':SEED}


def sizes(flags, mask):
    s=flags.filter(mask)
    return {'candidates':len(s),'feeds':s[KEY].n_unique()}


def iso(ts):
    return datetime.fromtimestamp(ts,tz=timezone.utc).isoformat()


def main():
    WORK.mkdir(parents=True,exist_ok=True)
    donors=pl.read_parquet(str(VAL/'*.parquet'),columns=SOURCE_COLUMNS)
    query=pl.read_parquet(str(TEST/'*.parquet'),columns=[*SOURCE_COLUMNS,ID])
    assert donors[KEY].n_unique()==len(donors) and query[KEY].n_unique()==len(query)
    known=donors.filter(pl.col('user_id')>0)
    max_ts=known['timestamp'].max(); min_ts=query['timestamp'].min()
    assert max_ts<min_ts
    flags=locate(query,donors)
    template=pl.read_parquet(TEMPLATE,columns=KEYS).sort(KEYS)
    assert flags.select(KEYS).equals(template) and flags.select(pl.struct(KEYS).n_unique()).item()==len(template)
    bpaths={'old':OLD_BANK['test']/'witness.parquet','recent':RECENT_BANK/'test/witness.parquet'}
    for name,p in bpaths.items():
        name_in='any_witness' if name=='old' else 'recent'
        source=pl.read_parquet(p,columns=[*KEYS,name_in]).sort(KEYS)
        assert source.select(KEYS).equals(template) and not source[name_in].null_count() and source.schema[name_in]==pl.Boolean
        flags=flags.with_columns(source[name_in].alias(name))
    v=pl.col('val_witness'); old=pl.col('old'); recent=pl.col('recent')
    flags=flags.with_columns((v&~(old|recent)).alias('added'))
    metadata=(query.select(KEY,'user_id',pl.col(ID).list.len().alias('size')).with_columns(
                pl.col('user_id').is_in(known['user_id'].unique().implode()).alias('has_self_doc')))
    flags=flags.join(metadata,on=KEY,how='left',validate='m:1',maintain_order='left')
    audit=replay(query,donors,flags)
    output=flags.select(*KEYS,'val_witness','added')
    out=WORK/'test-val.parquet';stage=out.with_suffix('.partial')
    output.write_parquet(stage,compression='zstd')
    back=pl.read_parquet(stage)
    assert back.equals(output)
    stage.replace(out)
    subs={'all':pl.lit(True),'known_target_buyer':pl.col('user_id')>0,
          'anonymous_target_buyer':pl.col('user_id')==0,'short':pl.col('size')<=50,
          'medium':pl.col('size').is_between(51,119),'long':pl.col('size')>=120}
    cover={}
    for name,m in subs.items():
        a=flags.filter(m)
        new=a.filter(pl.col('added'))
        had_old=set(a.filter(old|recent)[KEY].unique().to_list())
        fresh_feeds=set(new[KEY].unique().to_list())
        cover[name]={'total_rows':len(a),'total_feeds':a[KEY].n_unique(),'two_bank_union':sizes(a,old|recent),
                'val_witness':sizes(a,v),'added':sizes(a,pl.col('added')),
                'previously_zero_covered_feeds_newly_covered':len(fresh_feeds-had_old)}
    result={'donor_source':'official validation user histories, all snapshots, two different IDs in the same snapshot',
            'raw_fields':{'validation':SOURCE_COLUMNS,'test':[*SOURCE_COLUMNS,ID]},
            'known_validation_snapshots':len(known),'distinct_known_donors':known['user_id'].n_unique(),
            'excluded_anonymous_donor_snapshots':len(donors)-len(known),
            'all_donor_snapshots_strictly_precede_all_queries':True,'last_donor_utc':iso(max_ts),'first_test_utc':iso(min_ts),
            'min_gap_seconds':min_ts-max_ts,'anonymous_query_rule':'Known donors only. Unknown query ID cannot be matched to a donor identity. A separate known-query-only coverage is reported.',
            'test_feeds_with_own_known_donor':metadata.filter(pl.col('has_self_doc')).height,
            'self_only_removed':sizes(flags,pl.col('with_self')&~v),
            'self_only_would_have_been_new_to_two_banks':sizes(flags,pl.col('with_self')&~v&~(old|recent)),
            'only_one_id_pseudo_matches_removed_after_owner_exclusion':sizes(flags,pl.col('one_shared_enough')&~v),
            'exclusive_intersections':{f'old{a}_recent{b}_val{c}':sizes(flags,(old==bool(a))&(recent==bool(b))&(v==bool(c)))
                                       for a in (0,1) for b in (0,1) for c in (0,1)},
            'coverage':cover,'raw_replay':audit,'source_files':{k:{'path':str(p),'sha256':digest(p)} for k,p in bpaths.items()},
            'feature_file':str(out),'feature_sha256':digest(out),'template_sha256':digest(TEMPLATE)}
    legacy=json.loads((HERE.parent/'recent/submission.json').read_text())
    for oldbit,newbit,name in ((1,0,'old_only'),(0,1,'recent_only'),(1,1,'both')):
        assert sizes(flags,(old==bool(oldbit))&(recent==bool(newbit)))['candidates']==legacy[name]
    report=HERE/'test-coverage.json'
    report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('coverage','self_only_removed','raw_replay')},indent=2),flush=True)

if __name__=='__main__':
    main()
