"""Additional audience, co-visit and history-match features for buyer-fold fine-tuning."""
import argparse
import fcntl
from pathlib import Path

import numba as nb
import numpy as np
import polars as pl
from avito_ranker.data import flatten
from avito_ranker.features import finetune_extras as published

from neural_prepare import write_json
from ..full_graph.pool import digest
from . import blocks, event_counts, sequence

OUT = Path(".cache/target040/reference-inputs/adapter-features")
COUNT = ["audience_log_all", *[f"audience_log_type_{k}" for k in range(1,11)]]
NAMES = [*COUNT,"audience_midrank","audience_signed_z","audience_gap","covisit_midrank",
         "candidate_centrality","history_best","history_top_three","history_best_log_position","history_match_exists"]


def midrank(name):
    rank = pl.col(name).rank("average").over("feed_id")
    return ((rank-1)/(pl.len().over("feed_id")-1)).cast(pl.Float32)


def build(split, table):
    src = blocks.Source(split)
    ids = flatten.read_flat(split,"cand_item_id")
    groups = np.repeat(src.feeds["feed_id"].to_numpy(),src.n)
    frame = pl.DataFrame(dict(feed_id=groups,item_id=ids)).join(table,on="item_id",
                how="left",validate="m:1",maintain_order="left")
    if frame.null_count().to_numpy().any():
        raise ValueError("Evaluation item missing from verified event-count index")
    frame = frame.select("feed_id","item_id",*[pl.col(n).cast(pl.Float32).log1p().alias(k)
                        for n,k in zip(event_counts.COLUMNS,COUNT,strict=True)])
    centrality, covis = [], []
    for part in blocks.order(len(src.n),split):
        with np.load(src.cache(int(part)),allow_pickle=False) as data:
            centrality.append(data["features"][:,blocks.NAMES.index("centrality")].astype("f4"))
        covis.append(np.load(sequence.OUT/split/f"{part:04d}.npy",mmap_mode="r")[:,0])
    frame = frame.with_columns(pl.Series("candidate_centrality",np.concatenate(centrality)),
                               pl.Series("covisit",np.concatenate(covis)))
    total = pl.col(COUNT[0])
    z = (total-total.mean().over("feed_id"))/(total.std(ddof=0).over("feed_id")+1e-6)
    frame = frame.with_columns(midrank(COUNT[0]).alias("audience_midrank"),
                               (z.sign()*z.abs().log1p()).alias("audience_signed_z"),
                               (total-total.max().over("feed_id")).alias("audience_gap"),
                               midrank("covisit").alias("covisit_midrank"))
    match = published.history_matches(split)
    best, top, position = [match[k] for k in published.HISTORY_MATCH_NAMES]
    found = np.isfinite(best)
    if not np.array_equal(found,np.isfinite(top)) or not np.array_equal(found,np.isfinite(position)):
        raise ValueError("History match fields differ in availability")
    np.testing.assert_array_less(position[found],np.repeat(src.h,src.n)[found])
    if np.any(position[found] < 0) or np.any(top[found] > best[found]+1e-6):
        raise ValueError("Invalid nearest-history match")
    frame = frame.with_columns(pl.Series("history_best",np.where(found,best,-1)),
                               pl.Series("history_top_three",np.where(found,top,-1)),
                               pl.Series("history_best_log_position",np.log1p(np.where(found,position,0))),
                               pl.Series("history_match_exists",found.astype("f4"))).select("feed_id","item_id",*NAMES)
    if not frame.select(pl.all_horizontal(pl.col(NAMES).is_finite()).all()).item() or frame.unique(["feed_id","item_id"]).height!=len(ids):
        raise ValueError("Incomplete adaptation columns")
    dest = OUT/(split+".parquet")
    pending = dest.with_suffix(".partial")
    frame.write_parquet(pending)
    pending.replace(dest)
    return dict(rows=len(ids),feeds=len(src.n),available_history=int(found.sum()),sha256=digest(dest))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads",type=int,default=3)
    args=p.parse_args()
    nb.set_num_threads(args.threads)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"build.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        counts=event_counts.OUT/"items.parquet"
        table=pl.read_parquet(counts,columns=["item_id",*event_counts.COLUMNS])
        results={}
        for split in ("val","test"):
            results[split]=build(split,table)
            print(split,results[split],flush=True)
        result=dict(columns=NAMES,counts_sha=digest(counts),history_kernel_sha=digest(Path(published.__file__)),
                    ranking="Within-feed midranks for tied candidates",splits=results)
        write_json(OUT/"receipt.json",result)
        write_json(Path(__file__).with_name("adapter-features.json"),result)


if __name__=="__main__":
    main()
