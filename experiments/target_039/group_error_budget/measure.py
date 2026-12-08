"""Measure exact recoverable binary NDCG for two independent ranking freedoms."""
import json

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.group_error_budget.inputs import DEFAULT, HERE, KEYS
from experiments.target_039.group_error_budget.oracle_exact import best_group_dcg
from experiments.target_039.production_policy_distillation.within_route.measure import load_reference


def budget(groups, labels):
    """Input is one complete feed in descending order of the archived r02."""
    discount = 1 / np.log2(2 + np.arange(len(labels)))
    ideal = discount[:labels.sum()].sum()
    if ideal == 0:
        raise ValueError("Expected at least one positive per competition feed")
    base = labels @ discount
    group_best = best_group_dcg(groups, labels, discount)
    _, first = np.unique(groups, return_index=True)
    first_five = groups[np.sort(first)[:5]]
    movable = np.isin(groups, first_five)
    five_best = (labels[~movable] @ discount[~movable]
                 + best_group_dcg(groups[movable], labels[movable], discount[movable]))
    within_best = 0.
    one_block = base
    for group in np.unique(groups[labels.astype(bool)]):
        belongs = groups == group
        n = belongs.sum()
        positives = labels[belongs].sum()
        within_best += discount[belongs][:positives].sum()
        # Move a single group to the beginning. Preserve r02 within it and in the entire remainder.
        promoted = labels[belongs] @ discount[:n] + labels[~belongs] @ discount[n:]
        one_block = max(one_block, promoted)
    if (base > within_best + 1e-10 or base > five_best + 1e-10 or
            max(one_block, five_best) > group_best + 1e-10 or
            max(within_best, group_best) > ideal + 1e-10):
        raise ValueError("Oracle violates a feasible ranking bound")
    return np.array([base, one_block, group_best, within_best, five_best]) / ideal


def main():
    ref, meta, ordre, baseline, _, hashes = load_reference()
    groups = pl.read_parquet(DEFAULT).filter(pl.col("wave")>0).sort(KEYS)
    if not groups.select(KEYS).equals(ref.select(KEYS)):
        raise ValueError("Incomplete official candidate universe")
    _, starts, sizes = np.unique(groups["feed_id"].to_numpy(), return_index=True, return_counts=True)
    np.testing.assert_array_equal(groups["rank"], np.repeat(sizes,sizes) + 1 - ordre)
    np.testing.assert_array_equal(groups["wave"].to_numpy()[starts] == 1, meta["tuning"])
    aligned = groups.with_columns(ref["target"]).sort("feed_id","rank")
    label = aligned["target"].to_numpy().astype(np.int64)
    group = aligned["group_key"].to_numpy()
    values = np.array([budget(group[s:s+n], label[s:s+n]) for s,n in zip(starts,sizes,strict=True)])
    names = ["r02","single_group_to_front","groups_only","within_groups_only","first_five_groups_slots"]
    np.testing.assert_allclose(values[:,0],baseline,atol=1e-12,rtol=0.)
    per = meta.select("feed_id","user_cluster","tuning").with_columns(
        *[pl.Series(name,v) for name,v in zip(names,values.T,strict=True)])
    order_path = HERE/"per_feed.parquet"
    per.write_parquet(order_path,compression="zstd")
    out = {}
    for name,mask in [("early",per["tuning"]),("late",~per["tuning"])]:
        sample = per.filter(mask)
        metrics = {col:float(sample[col].mean()) for col in names}
        gap = 1. - metrics["r02"]
        gain = {k:v-metrics["r02"] for k,v in metrics.items() if k!="r02"}
        # Average marginal gain across both orders of granting the two freedoms.
        inter = (gain["groups_only"]+1.-metrics["within_groups_only"])/2.
        intra = (gain["within_groups_only"]+1.-metrics["groups_only"])/2.
        np.testing.assert_allclose(inter+intra,gap,atol=1e-12)
        out[name] = {"feeds":len(sample),"ndcg":metrics,"gain_vs_r02":gain,"gap_to_perfect":gap,
                     "both_freedoms":1.,"interaction":gap-gain["groups_only"]-gain["within_groups_only"],
                     "mean_marginal_allocation":{"group":inter,"within":intra,"group_share":inter/gap,
                                                 "within_share":intra/gap}}
    result = {"group":"Category × previously frozen first-stage SID; missing vector gets a category-specific bucket.",
              "definition":"Full NDCG on fixed, observed labels; group-only is the best exact interleaving of fixed r02 "
                           "queues. Within-only fills each group's original slots with its positives first.",
              "waves":out,"sha256":{"groups":digest(DEFAULT),"per_feed":digest(order_path),"r02":hashes["r02"]}}
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(out),flush=True)


if __name__ == "__main__":
    main()
