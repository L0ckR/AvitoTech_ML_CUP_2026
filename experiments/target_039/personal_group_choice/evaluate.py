"""Evaluate frozen rankings on every candidate of both randomized holdouts."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from evaluate import ranking_metrics
from experiments.neural_fulltrain_20261117.compare import digest, ordinal, paired_bootstrap
from experiments.target_039.group_error_budget.inputs import DEFAULT as GROUPS
from experiments.target_039.group_error_budget.metric_check import metrics
from experiments.target_039.production_policy_distillation.within_route.measure import load_reference

HERE = Path(__file__).resolve().parent
PREDICTIONS = Path("/tmp/avito-personal-group-choice/predictions.parquet")
KEYS = ["feed_id", "item_id"]
MEASURES = ["full_ndcg", "ndcg_at_5", "ndcg_at_10"]


def read_frozen(path):
    arms = ["signal", "swap"]
    schema = pl.read_parquet_schema(path)
    arms.extend(name for name in ("no_history", "own_on_swap", "signal_fixed", "swap_fixed") if name in schema)
    if ("signal_fixed" in arms) != ("swap_fixed" in arms):
        raise ValueError("Fixed-weight sensitivity requires both matched arms")
    table = pl.read_parquet(path, columns=[*KEYS, "r02_rank", *arms]).sort(KEYS)
    if table.null_count().to_numpy().any():
        raise ValueError("Incomplete predictions")
    if not all(table.schema[c].is_integer() for c in [*KEYS, "r02_rank"]):
        raise ValueError("Integer candidate keys and positions required")
    if not all(table.schema[c].is_numeric() and table[c].is_finite().all() for c in arms):
        raise ValueError("Nonfinite score")
    return table.with_columns(pl.col(*KEYS, "r02_rank").cast(pl.Int64)), arms


def allowed_moves(feed, group, original):
    """Top five distinct groups in the original r02 on each feed; queue-order checks."""
    _, starts, sizes = np.unique(feed, return_index=True, return_counts=True)
    eligible = np.empty(len(feed), dtype=bool)
    for start, size in zip(starts, sizes, strict=True):
        take = slice(start, start + size)
        sorted_groups = group[take][np.argsort(original[take])]
        _, first = np.unique(sorted_groups, return_index=True)
        eligible[take] = np.isin(group[take], sorted_groups[np.sort(first)[:5]])
    order = np.lexsort((original, group, feed))
    adjacent = (np.diff(feed[order]) == 0) & (np.diff(group[order]) == 0)
    return eligible, order, adjacent


def assert_moves(rank, original, permitted):
    eligible, ordered, adjacent = permitted
    if not np.array_equal(rank[~eligible], original[~eligible]):
        raise ValueError("A candidate outside the first five r02 groups moved")
    if np.any(np.diff(rank[ordered])[adjacent] <= 0):
        raise ValueError("Within-group order changed")


def deltas(test, control, users):
    difference = test - control
    difference[np.abs(difference) < 1e-14] = 0.
    result = paired_bootstrap(difference, users)
    return {"delta":result["delta_ndcg"], "paired_user_ci95":result["ci95"],
            "improved_feeds":result["improved_feeds"], "degraded_feeds":result["degraded_feeds"],
            "unchanged_metric_feeds":int((difference == 0).sum())}


def movements(test, control, labels, starts, feed_mask):
    row_mask = np.repeat(feed_mask, np.diff(np.r_[starts, len(test)]))
    moved = test != control
    result = {"moved_candidates":int(moved[row_mask].sum()),
              "changed_feeds":int(np.logical_or.reduceat(moved, starts)[feed_mask].sum())}
    for k in [1,5,10]:
        entered = (test <= k) & (control > k)
        exited = (test > k) & (control <= k)
        if entered[row_mask].sum() != exited[row_mask].sum():
            raise ValueError("Top-k occupied-slot mismatch")
        order_changed = (moved & ((test <= k) | (control <= k)))
        result[f"top{k}"] = {
            "changed_order_feeds":int(np.logical_or.reduceat(order_changed,starts)[feed_mask].sum()),
            "changed_membership_feeds":int(np.logical_or.reduceat(entered,starts)[feed_mask].sum()),
            "entries":int(entered[row_mask].sum()),
            "positives_entered":int(labels[row_mask & entered].sum()),
            "positives_exited":int(labels[row_mask & exited].sum()),
        }
    return result


def evaluate(path=PREDICTIONS, output=HERE):
    frozen_hash = digest(path)
    table, arms = read_frozen(path)
    expected, meta, r02_ordinal, official_ndcg, _, hashes = load_reference()
    grouped = pl.read_parquet(GROUPS).filter(pl.col("wave") > 0).sort(KEYS)
    if not expected.select(KEYS).equals(table.select(KEYS)) or not grouped.select(KEYS).equals(table.select(KEYS)):
        raise ValueError("Held candidate keys differ")
    feed, item = (table[c].to_numpy() for c in KEYS)
    ids, starts, sizes = np.unique(feed, return_index=True, return_counts=True)
    np.testing.assert_array_equal(ids, meta["feed_id"])
    rows_end = np.repeat(1 + sizes, sizes)
    original = table["r02_rank"].to_numpy()
    np.testing.assert_array_equal(original, rows_end - r02_ordinal.astype(np.int64))
    np.testing.assert_array_equal(original, grouped["rank"])
    early = meta["tuning"].to_numpy()
    np.testing.assert_array_equal(grouped["wave"].to_numpy() == 1, np.repeat(early, sizes))
    np.testing.assert_array_equal(expected["tuning"], grouped["wave"].to_numpy() == 1)
    np.testing.assert_array_equal([early.sum(), (~early).sum()], [2069, 4811])
    permitted = allowed_moves(feed, grouped["group_key"].to_numpy(), original)
    y = expected["target"].to_numpy()
    users = meta["user_cluster"].to_numpy()
    ranks = {"r02":original}
    for arm in arms:
        ranks[arm] = rows_end - ordinal(feed, item, table[arm].to_numpy()).astype(np.int64)
        assert_moves(ranks[arm], original, permitted)
    quality = {name:metrics(ranks[name], y, starts) for name in ranks}
    np.testing.assert_allclose(quality["r02"]["full_ndcg"], official_ndcg, rtol=0, atol=1e-12)
    per = meta.select("feed_id", "tuning", "user_cluster").with_columns(pl.Series("size", sizes))
    for name, rank in ranks.items():
        per = per.with_columns(
            *[pl.Series(f"{name}_{m}", quality[name][m]) for m in MEASURES],
            *[pl.Series(f"{name}_positive_top{k}", np.add.reduceat((rank<=k)*y, starts, dtype=np.int64))
              for k in (1,5,10)],
            pl.Series(f"{name}_moved_candidates", np.add.reduceat(rank!=original, starts, dtype=np.int64)))
    primary = [(a, "r02") for a in ("signal", "swap")] + [("signal", "swap")]
    diagnostic = [(a,"r02") for a in arms if a not in ("signal","swap")]
    diagnostic += [("signal", a) for a in ("no_history","own_on_swap") if a in arms]
    if "signal_fixed" in arms:
        diagnostic.append(("signal_fixed", "swap_fixed"))
    waves = {}
    for wave, mask in (("early", early), ("late", ~early)):
        rows = np.repeat(mask, sizes)
        scores = {name:{m:float(v[m][mask].mean()) for m in MEASURES} for name,v in quality.items()}
        for name, rank in ranks.items():
            official = ranking_metrics(feed[rows], y[rows], -rank[rows])
            np.testing.assert_allclose(scores[name]["full_ndcg"], official["ndcg"], rtol=0, atol=1e-12)
        diff = {}
        for a,b in primary + diagnostic:
            diff[f"{a}_vs_{b}"] = {
                "metrics":{m:deltas(quality[a][m][mask], quality[b][m][mask], users[mask]) for m in MEASURES},
                "movement":movements(ranks[a], ranks[b], y, starts, mask)}
        waves[wave] = {"feeds":int(mask.sum()), "user_clusters":len(np.unique(users[mask])),
                       "candidates":int(rows.sum()), "positives":int(y[rows].sum()),
                       "movable_group_candidates":int(permitted[0][rows].sum()), "scores":scores, "contrasts":diff}
    output.mkdir(parents=True,exist_ok=True)
    dest = output/"per_feed.parquet"
    per.write_parquet(dest,compression="zstd")
    if digest(path) != frozen_hash:
        raise ValueError("Predictions changed during evaluation")
    hashes.update(predictions=frozen_hash,groups=digest(GROUPS),per_feed=digest(dest),evaluator=digest(__file__))
    report = {"metric":"Feed macro-averages. NDCG@k divides DCG@k by the ideal DCG@k for that complete feed.",
              "moves":"Checked original r02 rank by (feed_id,item_id), all group queues and every slot outside the first five groups.",
              "intervals":"5000 paired percentile user-cluster bootstrap samples of fixed predictions per wave; pointwise descriptive intervals.",
              "primary_contrasts":[f"{a}_vs_{b}" for a,b in primary],
              "diagnostic_contrasts":[f"{a}_vs_{b}" for a,b in diagnostic],"waves":waves,"sha256":hashes}
    (output/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return waves


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, nargs="?", default=PREDICTIONS)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    for wave, stats in evaluate(args.predictions,args.output).items():
        print(wave, stats["scores"], flush=True)
