"""Independent raw donor-roster and witness-count replay on four outcome/support strata."""
import json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import polars as pl

from ..data import WORK,SHARED,FILES,VFILES,KEY,ID,HIST
from ...shared_assortment.stage import DONOR_END
from ...choice_expert.evaluate import FIT_END,TUNE_END

HERE=Path(__file__).resolve().parent

def utc(v):
    return datetime.fromtimestamp(int(v),timezone.utc).isoformat()

def main():
    rng=np.random.default_rng(681270)
    donors=pl.read_parquet(SHARED/'donors.parquet').select(KEY,'user_id','timestamp').sort('user_id')
    check=pl.scan_parquet(FILES).filter((pl.col('timestamp')<DONOR_END)&(pl.col('user_id')>0)).select(KEY,'user_id','timestamp').collect()
    vv=pl.scan_parquet(VFILES).select(KEY,'timestamp','user_id').collect()
    check=(check.filter(~pl.col('user_id').is_in(vv['user_id'].unique().implode())).sort('user_id','timestamp',KEY).unique('user_id',keep='first',maintain_order=True))
    assert check.equals(donors.select(check.columns)) and donors['timestamp'].max()<vv['timestamp'].min()
    frame=pl.read_parquet(SHARED/'query.parquet')
    scores=np.memmap(WORK/'scores.bin',mode='r',dtype='f4',shape=(len(frame),2,7));qmeta=pl.read_parquet(WORK/'queries.parquet').sort('q');mapping=np.fromfile(WORK/'matched.bin','i4')
    own=scores[:,0,1];sh=scores[:,1,1];y=frame['target'].to_numpy();q=frame['q'].to_numpy();ti=frame['timestamp'].to_numpy();v=(frame['wave']=='v').to_numpy();deg=scores[:,0,0]
    sample=[]
    for held in [v&(ti>FIT_END)&(ti<=TUNE_END),v&(ti>TUNE_END)]:
        for outcome in [False,True]:
            for support in [False,True]:
                valid=np.flatnonzero(held&(y==outcome)&((own>0)==support))
                # Oversample control-positive and high-degree cases for a meaningful two-arm replay.
                pools=[valid[sh[valid]>0],valid[(deg[valid]>=5)&(sh[valid]==0)],valid[(deg[valid]<5)&(sh[valid]==0)]]
                selected=np.concatenate([rng.choice(z,min(16,len(z)),replace=False) for z in pools]);sample.extend(selected.tolist())
    sample=np.array(sample);nums=q[sample];others=mapping[nums];feeds=qmeta[KEY].to_numpy()
    need=np.unique(np.r_[feeds[nums],feeds[others]]);wanted=(pl.scan_parquet(VFILES).select(KEY,HIST).filter(pl.col(KEY).is_in(need)).collect())
    histories={k:set(v) - {0} for k,v in wanted.iter_rows()}
    ids=frame[ID].to_numpy()[sample];hist=[[histories[int(feeds[j])]-{int(i)} for j,i in zip(source,ids)] for source in [nums,others]]
    uniq=np.unique(ids);buyerframes=donors[KEY].to_numpy();subset={int(i):np.flatnonzero(ids==i) for i in uniq}
    deg_raw=np.zeros(len(sample),int);counts=np.zeros((len(sample),2),int)
    examples=[]
    for j,path in enumerate(FILES):
        rows=(pl.scan_parquet(path).select(KEY,HIST).filter(pl.col(KEY).is_in(buyerframes)&pl.col(HIST).list.eval(pl.element().is_in(uniq)).list.any()).collect())
        for feed,items in rows.iter_rows():
            s=set(items)
            for i in s.intersection(subset):
                at=subset[i];deg_raw[at]+=1
                for loc in at:
                    for arm in (0,1):
                        if hist[arm][loc].intersection(s):
                            counts[loc,arm]+=1
                            if arm==0 and len(examples)<10 and y[sample[loc]]:examples.append(dict(query=int(feeds[nums[loc]]),item=int(i),donor=int(feed),second_item=int(min(hist[arm][loc].intersection(s)))))
        if (j+1)%128==0:print(j+1,int(counts.sum()),flush=True)
    np.testing.assert_array_equal(deg_raw,deg[sample]);np.testing.assert_array_equal(counts[:,0],own[sample]);np.testing.assert_array_equal(counts[:,1],sh[sample])
    ownu=qmeta['user_id'].to_numpy();qtt=qmeta['timestamp'].to_numpy()
    sel=np.unique(q[v]); wd=(qtt[mapping[sel]]-qtt[sel]);valid=(ownu[sel]>0)&(ownu[mapping[sel]]>0)
    report=dict(raw_train_shards=len(FILES),official_slates=len(vv),roster_users=len(donors),donor_max_utc=utc(donors['timestamp'].max()),official_minimum_utc=utc(vv['timestamp'].min()),cross_arm_known_owner_collisions=int(np.sum(ownu[sel][valid]==ownu[mapping[sel]][valid])),control_profile_after_query=int((wd>0).sum()),raw_checked=len(sample),raw_distinct_items=len(uniq),raw_covered=int((counts[:,0]>0).sum()),raw_positives=int(y[sample].sum()),raw_covered_positives=int(((counts[:,0]>0)&(y[sample]>0)).sum()),raw_distinct_witness_sum=int(counts[:,0].sum()),raw_control_covered=int((counts[:,1]>0).sum()),discrepancies=0,examples=examples)
    test=pl.scan_parquet('/tmp/avito-ml-cup-2026/neural-raw/test/impressions/*.parquet').select(KEY,'user_id','timestamp').collect().sort('timestamp',KEY)
    present=test['user_id'].is_in(donors['user_id'].implode()).to_numpy();on_public=test['timestamp'].to_numpy()<=1790497920
    assert int(on_public.sum())==8580
    overlap=dict(test_feeds=len(test),known_test_buyers=test.filter(pl.col('user_id')>0)['user_id'].n_unique(),present_in_original_val_donors=int(present.sum()),distinct_affected_test_buyers=test.filter(pl.Series(present))['user_id'].n_unique(),public_affected_feed_count=int((present&on_public).sum()))
    (HERE/'test-donor-overlap.json').write_text(json.dumps(overlap,indent=2)+'\n')
    (HERE/'raw.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)

if __name__=='__main__':main()
