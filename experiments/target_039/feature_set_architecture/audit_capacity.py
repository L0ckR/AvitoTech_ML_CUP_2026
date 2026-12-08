"""Measure the exact label-oracle reach under the frozen logit residual interval."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import KEYS, per_feed_ndcg

HERE = Path(__file__).resolve().parent
RAW = Path("/tmp/avito-model-plan/real_val/impressions")
R02 = Path("/tmp/avito-fulltrain/results/train-r02/ensemble-validation.parquet")


def main():
    raw = pl.scan_parquet(sorted(RAW.glob("*.parquet"))).filter(pl.col("timestamp") > 1790110848)
    expected = raw.select(
        "feed_id", "item_id", "target", (pl.col("timestamp") <= 1790233728).alias("tuning")
    ).explode("item_id", "target").sort(KEYS).collect()
    baseline = pl.read_parquet(R02).sort(KEYS)
    if not expected.equals(baseline.select(expected.columns)):
        raise ValueError("Archived baseline differs from raw validation labels")
    feed,item,target,rank = (baseline[k].to_numpy() for k in (*KEYS,"target","score"))
    counts = np.unique(feed,return_index=True,return_counts=True)
    _, starts, length = counts
    slot = np.repeat(length,length)
    p = (rank-.5)/slot
    anchor = .65 * np.log(p/(1-p))
    delta = .35
    # Raising each positive and lowering each negative simultaneously realizes
    # every favorable crossing permitted by the cap.
    oracle = anchor + np.where(target>0,delta,-delta)
    do = per_feed_ndcg(feed,target,oracle)[1] - per_feed_ndcg(feed,target,rank)[1]
    top = np.lexsort((item,-rank,feed))
    winner = top[starts]
    top2 = top[starts+1]
    margins = anchor[winner] - anchor[top2]
    if margins.min() <= 2*delta:
        raise ValueError("Unexpected ability to make a first-position swap")
    np.testing.assert_array_equal(winner,np.lexsort((item,-oracle,feed))[starts])
    tuning = baseline["tuning"].to_numpy()[starts]
    tables={}
    for name,wave in (("early",tuning),("late",~tuning)):
        tables[name]={
            group:{"feeds": int(rows.sum()),"true_label_oracle_delta":float(do[rows].mean()),
                   "oracle_improved_feeds":int((do[rows]>0).sum())}
            for group, rows in (("full",wave),("short",wave&(length<=50)))
        }
    result={"anchor_scale":.65,"absolute_residual_limit":delta,
            "minimum_observed_top1_score_gap":float(margins.min()),
            "maximum_observed_top1_score_gap":float(margins.max()),
            "top1_fixed_for_every_feed_under_even_oracle_residuals":True,"evaluation":tables}
    (HERE/"capacity.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
