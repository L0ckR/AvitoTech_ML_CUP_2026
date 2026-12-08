"""Attribute the observed gap to a perfect list to positives at their r02 ranks."""
import json

import numpy as np
import polars as pl

from experiments.target_039.intent_switch.train import CANDIDATES, HERE, KEYS, WORK
from experiments.target_039.production_policy_distillation.within_route.measure import load_reference


def measure(frame):
    positives = frame.sort("feed_id","rank").filter(pl.col("target")==1)
    if positives["feed_id"].n_unique() != frame["feed_id"].n_unique():
        raise ValueError("Expected a positive in every feed")
    _, starts, counts = np.unique(positives["feed_id"], return_index=True, return_counts=True)
    ideal_position = np.arange(len(positives)) - np.repeat(starts, counts) + 1
    discounts = np.r_[0., 1/np.log2(2+np.arange(frame["rank"].max()))]
    ideal = discounts.cumsum()[counts]
    loss = (discounts[ideal_position] - discounts[positives["rank"].to_numpy()])/np.repeat(ideal, counts)
    covered = positives["available"].to_numpy()
    same = positives["last_same"].to_numpy()
    ranks = positives["rank"].to_numpy()
    masks = {"same_as_latest":covered & same, "other_than_latest":covered & ~same, "no_node_or_history":~covered}
    result = {}
    for name, take in masks.items():
        result[name] = {"positives":int(take.sum()), "positives_below_10":int((take & (ranks>10)).sum()),
                        "share_of_observed_gap":float(loss[take].sum()/loss.sum())}
    ndcg = float(1-loss.sum()/len(starts))
    return {"ndcg":ndcg, "positives":len(positives), "groups":result}


def main():
    official, *_ = load_reference()
    base = pl.read_parquet(CANDIDATES,columns=[*KEYS,"rank","wave","target"])
    held = base.filter(pl.col("wave")>0).drop("target").join(
        official.select(*KEYS,"target"),on=KEYS,how="left",validate="1:1")
    all_rows = pl.concat([base.filter(pl.col("wave")==0),held.select(base.columns)],how="vertical_relaxed")
    features = pl.read_parquet(WORK/"features.parquet",columns=[*KEYS,"available","last_same"])
    frame = all_rows.join(features,on=KEYS,how="left",validate="1:1")
    if frame.null_count().to_numpy().any():
        raise ValueError("Incomplete candidate match")
    result = {name:measure(frame.filter(pl.col("wave")==i)) for i,name in enumerate(["fit","early","late"])}
    controls = json.loads((HERE/"results.json").read_text())
    for wave in ["early","late"]:
        expected = controls["waves"][wave]["ndcg"]["r02"]
        np.testing.assert_allclose(result[wave]["ndcg"],expected,atol=1e-12,rtol=0.)
    (HERE/"error_budget.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main()
