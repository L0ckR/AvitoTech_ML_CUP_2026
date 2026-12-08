"""Compare a stratified sample against the pinned Hivaze implementation and raw impressions."""
import hashlib
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl

from . import exposure as local
from ...sequential_transducer.stage import inventory

COMMIT="aeb69b77d3c23fc5ce05d126a0899a65fe4e7027"
AUTHOR=Path("/tmp/avito-retrieved-history-ranker/grouped-upstream")/COMMIT


def blob(path):
    raw=path.read_bytes()
    return hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()


def check():
    sys.path.insert(0,str(AUTHOR))
    from avito_ranker.features import exposure as official
    from avito_ranker.data import flatten
    if (blob(Path(official.__file__))!="bdfd3928f088c4be5ef023aebc7713dd7eaf1408"
            or blob(Path(flatten.__file__))!="78207b71434500c8f4f7a51462ee01794b015c65"):
        raise ValueError("The pinned author implementation changed")
    query=[]
    rng=np.random.default_rng(263493)
    profiles={}
    for split,k in (("train",264),("train",335),("val",0),("val",1),("test",0),("test",1)):
        feed,ts,off,iid=local.native(split,k)
        values=local.read(split,k)
        day=np.repeat(local.moscow_day(ts),np.diff(off))
        chosen=[]
        for sign in (values==0,values==1,((2<=values)&(values<50)),values==50):
            idx=np.flatnonzero(sign)
            chosen.extend(rng.choice(idx,size=min(75,len(idx)),replace=False))
        if split=="train":
            first=np.flatnonzero(day==20702)
            chosen.extend(first[:15])
        for j in np.unique(chosen):
            query.append((split,int(day[j]),int(iid[j]),int(values[j])))
        profiles[f"{split}-{k:03d}"]=dict(sampled_rows=len(np.unique(chosen)),export_sha256=local.sha(split,k))
    unique=np.unique([p[2] for p in query])
    wanted=np.zeros(local.WIDTH,dtype=bool)
    wanted[unique]=True
    sampled_ids=[]
    sampled_ts=[]
    rows=0
    for k,path in sorted(inventory("train").items()):
        raw=pl.read_parquet(path,columns=["timestamp","item_id"],parallel="none")
        col=raw["item_id"]
        off=np.r_[0,col.list.len().to_numpy().cumsum(dtype="i8")]
        item=col.explode()
        if raw["timestamp"].null_count() or item.null_count():
            raise ValueError("Missing identifier/timestamp in raw data")
        ids=item.to_numpy()
        hits=np.flatnonzero(wanted[ids])
        if hits.size:
            group=np.searchsorted(off[1:],hits,side="right")
            sampled_ids.append(ids[hits])
            sampled_ts.append(raw["timestamp"].to_numpy()[group])
        rows+=len(ids)
    if rows!=local.SIZES["train"]:
        raise ValueError("Raw full-train exposure replay is incomplete")
    all_item=np.concatenate(sampled_ids)
    timestamps=np.concatenate(sampled_ts)
    # All occurrences of each chosen item are retained. Each such row is one
    # synthetic single-candidate feed with its exact original timestamp, an
    # equivalence for this item/day-only counter.
    d=local.moscow_day(timestamps)
    np.testing.assert_array_equal(d,flatten.moscow_day(timestamps))
    edge=20702*86400-10800
    boundary=np.array([edge-1,edge,edge+1],dtype="i8")
    np.testing.assert_array_equal(local.moscow_day(boundary),[20701,20702,20702])
    np.testing.assert_array_equal(local.moscow_day(boundary),flatten.moscow_day(boundary))
    data={"cand_fidx":np.arange(len(all_item),dtype="i4"),"cand_item_id":all_item}
    with patch.object(official,"read_feeds",return_value=pl.DataFrame({"timestamp":timestamps})), \
         patch.object(official,"read_flat",side_effect=lambda split,name,mmap=False:data[name]):
        before,ids,total=official.train_impressions_before()
    prior=dict(zip(zip(d.tolist(),all_item.tolist()),before.tolist()))
    tq=np.array([r[2] for r in query],dtype=np.int64)
    out=official.lookup_total(ids,total,tq)
    for j,(split,day,item,value) in enumerate(query):
        if split=="train":
            out[j]=prior[(day,item)]
    expected=np.minimum(out,50).astype("u1")
    observed=np.array([q[3] for q in query],dtype=np.uint8)
    np.testing.assert_array_equal(expected,observed)
    np.testing.assert_array_equal(official.cap_and_log(out).view("u4"),np.log1p(observed.astype("f4")).view("u4"))
    np.testing.assert_array_equal(official.lookup_total(ids,total,np.array([local.WIDTH+10])),[0])
    sentinel=official.cap_and_log(np.array([0,1,49,50,99999,np.nan]))
    assert np.isfinite(sentinel[:-1]).all() and np.isnan(sentinel[-1]) and sentinel[3]==sentinel[4]
    local._commit_json(local.HERE/"exposure-proof.json",dict(pinned_commit=COMMIT,upstream_blob=blob(Path(official.__file__)),
          calendar_blob=blob(Path(flatten.__file__)),sample_source="all raw candidate-list impressions of every queried item on all 512 train shards; public code recomputed before-day and total counts",
          replayed_train_candidates=rows, distinct_query_items=len(unique),sample_rows=len(query),raw_train_occurrences_for_query_items=len(all_item),
          raw_sha256=local._hash(observed),max_abs_count_error=0,logged_float32_bit_mismatches=0,source_null_items_or_timestamps=0,
          missing_item_lookup_zero=True,moscow_midnight_second_boundaries_verified=True,upstream_nan_after_log="NaN; official production counts are integer and have no NaNs",
          sample_splits=profiles))
    print("independent author parity",len(query),len(unique),len(all_item),rows,flush=True)


if __name__=="__main__":
    check()
