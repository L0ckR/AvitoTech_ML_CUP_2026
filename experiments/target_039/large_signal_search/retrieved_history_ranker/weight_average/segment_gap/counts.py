"""Reconstruct the author's LUO and train-exposure diagnostic segments from public raw IDs."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import polars as pl

from ....sequential_transducer.stage import inventory
from ... import evaluate as ev

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "count-segments.parquet"


def flattened(series):
    a = series.filter(series.list.len().fill_null(0) > 0).explode().to_numpy()
    if a.dtype.kind not in "iu" or a.min(initial=1) < 1:
        raise ValueError(f"Missing or invalid raw IDs in {series.name}")
    return a


def add(table, lut, raw):
    if raw.max(initial=0) >= len(lut):
        raw = raw[raw < len(lut)]
    ids = lut[raw]
    # Coordinate 0 is a sentinel, unrelated to the mapped val item IDs at 1+.
    hits = ids[ids != 0]
    np.add.at(table, hits, 1)


def main():
    with np.load(ev.DATA) as d:
        f,i,y,off,t = (d[k] for k in ("f","i","y","off","t"))
    unique = np.unique(i)
    lut = np.zeros(int(unique[-1])+1, dtype=np.int32)
    lut[unique] = np.arange(1,len(unique)+1,dtype=np.int32)
    pop = np.zeros(len(unique)+1,np.uint32)
    imp = np.zeros_like(pop)
    paths = {s:list(inventory(s).values()) for s in ("train","val","test")}
    val = pl.read_parquet(paths["val"], columns=["feed_id","user_id","timestamp"]).sort("feed_id")
    test = pl.read_parquet(paths["test"], columns=["feed_id","user_id","timestamp"])
    np.testing.assert_array_equal(val["feed_id"].to_numpy(),f[off[:-1]])
    uid = val["user_id"].to_numpy()
    times = t[off[:-1]]
    latest = pl.concat([val,test]).group_by("user_id").agg(pl.col("timestamp").max().alias("latest"))
    excluded = (uid != 0) & (times < val.join(latest,on="user_id",maintain_order="left")["latest"].to_numpy())
    if excluded.sum()!=117:
        raise ValueError("Wrong roster for positive-user future-snapshot subtraction")
    later_by_owner = {owner: [] for owner in uid[excluded]}
    train_users = []
    totals = {}
    for name, shards in paths.items():
        events = feeds = candidates = 0
        for p in shards:
            cols = ["history__item_id","user_id","timestamp"] + (["item_id"] if name == "train" else [])
            frame = pl.read_parquet(p, columns=cols, parallel="none")
            ids = flattened(frame["history__item_id"])
            add(pop,lut,ids)
            events += len(ids)
            feeds += len(frame)
            if name == "train":
                if frame["timestamp"].max() >= times.min():
                    raise ValueError("A train snapshot overlaps validation time")
                train_users.append(frame["user_id"].to_numpy())
                offers = flattened(frame["item_id"])
                candidates += len(offers)
                add(imp,lut,offers)
            else:
                mask = np.isin(frame["user_id"].to_numpy(),list(later_by_owner))
                for hist, owner, ts in frame.filter(mask).iter_rows():
                    later_by_owner[owner].append((ts,np.asarray(hist or [],dtype=np.int32)))
        totals[name] = dict(feeds=feeds,history_events=events,train_candidate_occurrences=candidates)
        print(name,totals[name],flush=True)
    if totals["train"]["train_candidate_occurrences"]!=246745836:
        raise ValueError("Incomplete train exposure inventory")
    hist_count = pop[lut[i]].astype(np.int32)
    train_count = imp[lut[i]]
    for g in np.flatnonzero(excluded):
        lo,hi = off[g:g+2]
        for ts, hist in later_by_owner[uid[g]]:
            if ts <= times[g] or len(hist)==0:
                continue
            keys,n = np.unique(hist,return_counts=True)
            v = i[lo:hi]
            ix = np.searchsorted(v,keys)
            keep = (ix<len(v)) & (v[np.minimum(ix,len(v)-1)]==keys)
            hist_count[lo+ix[keep]] -= n[keep].astype(np.int32)
    if hist_count.min()<0:
        raise ValueError("Negative count after same-owner subtraction")
    hist0 = np.add.reduceat((hist_count==0).astype(np.int32),off[:-1])
    cold_pos = np.add.reduceat(((hist_count==0)&(y>0)).astype(np.int32),off[:-1])
    largest_hist = np.maximum.reduceat(hist_count * y,off[:-1])
    largest_imp = np.maximum.reduceat(train_count * y,off[:-1])
    train_keys, nfeeds = np.unique(np.concatenate(train_users),return_counts=True)
    idx = np.searchsorted(train_keys,uid).clip(max=len(train_keys)-1)
    roster = np.where(train_keys[idx] == uid,nfeeds[idx],0)
    frame = pl.DataFrame(dict(feed_id=f[off[:-1]],cold_items=hist0,cold_positives=cold_pos,
                              highest_positive_history_count=largest_hist.astype("i4"),
                              highest_positive_train_impressions=largest_imp.astype("i4"),
                              train_feeds=roster,later_snapshot=excluded))
    with NamedTemporaryFile(dir=HERE,suffix=".parquet") as tmp:
        dst=Path(tmp.name)
        frame.write_parquet(dst)
        if OUTPUT.is_file():
            if ev.sha(OUTPUT)!=ev.sha(dst):
                raise ValueError("Previous archived aggregate changed")
        else:
            import os
            os.link(dst,OUTPUT)
    ev.write_report(HERE/"count-inputs.json",dict(totals=totals,excluded=117,rows=len(frame),output_sha=ev.sha(OUTPUT),
                   source_data_sha=ev.sha(ev.DATA),input_rule="All snapshots across train, val and test except strictly later snapshots of the same nonzero user. Counts only define retrospective comparison cohorts."))


if __name__ == "__main__":
    main()
