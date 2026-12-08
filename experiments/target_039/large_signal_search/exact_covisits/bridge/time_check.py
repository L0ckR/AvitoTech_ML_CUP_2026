"""Audit time and identity exclusions with raw snapshots and whole timestamp blocks."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest
from ..release.features import KEY,ID,HIST,VAL

HERE=Path(__file__).resolve().parent
FLAGS=Path('/tmp/avito-exact-bridge/expanding/flags.npy')
OFFICIAL=Path('/tmp/avito-exact-validation-replay/witness.parquet')
KEYS=[KEY,ID]
SEED=207196
FIELDS=[KEY,'timestamp','user_id',HIST,ID]
METRICS=['past_foreign','ever_foreign','past_incl_self','tied_foreign','own_same_time','future_foreign']


def allrows(raw):
    meta=raw.select(KEY,'user_id','timestamp')
    # "edge" here is a single observed item in an exact donor snapshot, with positive ID.
    h=(raw.select(KEY,pl.col(HIST).list.unique().alias('h')).explode('h').filter(pl.col('h')>0))
    donor=(h.join(meta.filter(pl.col('user_id')>0),on=KEY,how='inner',validate='m:1')
           .rename({KEY:'d','timestamp':'dt','user_id':'du'}))
    shares=(h.join(donor.select('d','h'),on='h',how='inner').group_by(KEY,'d').agg(pl.len().alias('common')))
    query=raw.select(KEY,ID).explode(ID).sort(KEYS)
    candidate_seen=h.rename({'h':ID}).with_columns(pl.lit(1,dtype=pl.UInt32).alias('appears'))
    pairs=(query.join(donor,left_on=ID,right_on='h',how='inner').join(shares,on=[KEY,'d'],how='inner',validate='m:1')
            .join(candidate_seen,on=KEYS,how='left',validate='m:1').filter(pl.col('common')>pl.col('appears').fill_null(0))
            .join(meta,on=KEY,how='inner',validate='m:1'))
    same=pl.col('du')==pl.col('user_id')
    d=pl.col('dt')-pl.col('timestamp')
    kinds=((d<0)&~same,~same,d<0,(d==0)&~same,(d==0)&same,(d>0)&~same)
    tags=(pairs.group_by(KEYS).agg([f.any().alias(k) for f,k in zip(kinds,METRICS,strict=True)]))
    return (query.join(tags,on=KEYS,how='left',validate='1:1',maintain_order='left')
            .with_columns(pl.col(METRICS).fill_null(False)).join(meta,on=KEY,how='inner',validate='m:1',maintain_order='left'))


def direct_replay(raw, actual):
    streams=raw.filter(pl.col('user_id')>0).group_by('user_id').agg(pl.col('timestamp').min().alias('first_seen'))
    groups=actual.join(streams,on='user_id',how='left',validate='m:1').group_by('timestamp').agg(
        (pl.col('tied_foreign')&~pl.col('past_foreign')).any().alias('tie_effect'),
        (pl.col('ever_foreign')&~pl.col('past_foreign')).any().alias('time_effect'),
        (pl.col('first_seen')<pl.col('timestamp')).any().alias('earlier_own_snapshot'),
        pl.col('own_same_time').any().alias('same_uid_at_same_time'),pl.lit(True).any().alias('uniform')).sort('timestamp')
    rng=np.random.default_rng(SEED); selected=set(); requested={}
    for name,n in [('tie_effect',32),('time_effect',24),('earlier_own_snapshot',24),('same_uid_at_same_time',16),('uniform',24)]:
        eligible=groups.filter(pl.col(name))['timestamp'].to_numpy()
        picked=rng.choice(eligible,size=min(len(eligible),n),replace=False)
        selected.update(map(int,picked))
        requested[name]={'eligible_blocks':len(eligible),'sampled_blocks':len(picked)}
    selected=pl.Series('selected',sorted(selected)).implode()
    group_raw=raw.filter(pl.col('timestamp').is_in(selected))
    feeds=set(group_raw[KEY].to_list())
    assert len(feeds)>100
    wanted={int(i) for items in group_raw[ID] for i in items if i>0}
    by_candidate={}
    for doc,ts,uid,history in raw.select(KEY,'timestamp','user_id',HIST).iter_rows():
        if uid<=0:
            continue
        events={int(h) for h in history if h>0}
        for i in events&wanted:
            by_candidate.setdefault(i,[]).append((ts,uid,events))
    feats={}
    for f,ts,uid,hs,items in group_raw.select(FIELDS).iter_rows():
        history={h for h in hs if h>0}
        for item in items:
            ans=[False]*len(METRICS)
            for t,owner,donor_history in by_candidate.get(item,()):
                # A single common item identical to the candidate is insufficient.
                if not any(h!=item and h in donor_history for h in history):
                    continue
                foreign=owner!=uid
                matched=[t<ts and foreign, foreign,t<ts,t==ts and foreign,t==ts and not foreign,t>ts and foreign]
                ans=[a or b for a,b in zip(ans,matched,strict=True)]
            feats[(f,item)]=ans
    subset=actual.filter(pl.col('timestamp').is_in(selected))
    ref=np.array([feats[k] for k in subset.select(KEYS).iter_rows()],bool)
    logical=subset.select(METRICS).to_numpy()
    np.testing.assert_array_equal(ref,logical)
    return {'seed':SEED,'sampled_strata_complete_timestamp_blocks':requested,'timestamp_blocks':subset['timestamp'].n_unique(),
            'feeds':len(feeds),'rows':len(ref),'mismatch_any_replayed_field':int((logical!=ref).sum()),
            'strict_candidate_witnesses':int(ref[:,0].sum()),'relax_time_new':int((ref[:,1]&~ref[:,0]).sum()),
            'allow_equal_time_new':int((ref[:,3]&~ref[:,0]).sum()),'same_time_own_witness_before_exclusions':int(ref[:,4].sum()),
            'any_past_self_unique_to_self':int((ref[:,2]&~ref[:,0]).sum())}


def main():
    raw=pl.read_parquet(str(VAL/'*.parquet'),columns=FIELDS)
    assert raw[KEY].n_unique()==len(raw)
    rec=allrows(raw)
    keys=pl.read_parquet(OFFICIAL,columns=KEYS)
    assert keys.equals(rec.select(KEYS))
    bits=np.load(FLAGS,mmap_mode='r');assert bits.shape==(len(rec),4)
    checks={}
    for i,k in [(0,'past_foreign'),(2,'past_incl_self'),(3,'ever_foreign')]:
        mismatches=int(np.count_nonzero(rec[k].to_numpy()!=bits[:,i]))
        checks[k]={'column':i,'hits':int(bits[:,i].sum()),'mismatches':mismatches}
        assert mismatches==0,(k,mismatches)
    def count(cond):
        vals=rec.filter(cond)
        return {'candidates':len(vals),'feeds':vals[KEY].n_unique(),'timestamp_blocks':vals['timestamp'].n_unique()}
    past=pl.col('past_foreign');ever=pl.col('ever_foreign');tie=pl.col('tied_foreign')
    full={'unrestricted_only':count(ever&~past),'admitting_equal_timestamps_only_would_add':count(tie&~past),
          'strictly_future_only':count(ever&~(past|tie)),
          'eligible_witness_exists_at_equal_rounded_second':count(tie),
          'prior_self_only':count(pl.col('past_incl_self')&~past),
          'own_equal_time_before_exclusions':count(pl.col('own_same_time'))}
    audit=direct_replay(raw,rec)
    output={'input_fields':FIELDS,'reference_sha256':digest(FLAGS),'no_labels_read':True,
            'known_donor_snapshots':raw.filter(pl.col('user_id')>0).height,
            'verified_candidates':len(rec),'verified_feeds':rec[KEY].n_unique(),'full_replay':checks,
            'rounding':full,'direct_raw_set_replay':audit}
    (HERE/'time-check.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2),flush=True)

if __name__=='__main__':
    main()
