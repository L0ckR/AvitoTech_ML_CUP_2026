"""Evaluate full candidate orders on the archived randomized r02 waves."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from evaluate import ranking_metrics
from experiments.neural_fulltrain_20261117.compare import digest, ordinal, paired_bootstrap, per_feed_ndcg
from experiments.target_039.audience_item_response.evaluate import positive_moves
from experiments.target_039.production_policy_distillation.within_route.measure import (
    FIT_END, TUNE_END, VAL, load_reference,
)

KEYS = ["feed_id", "item_id"]
ARMS = ["signal", "control", "support", "dose", "dose_control"]
MASKS = ["supported", "target_region"]
PAIRS = [
    ("signal", "r02"), ("signal", "control"), ("signal", "support"), ("control", "r02"),
    ("support", "r02"), ("dose", "r02"), ("dose", "dose_control"), ("dose_control", "r02"),
]


def inputs(path):
    expected, meta, base, base_ndcg, _, hashes = load_reference()
    forecast = pl.read_parquet(path, columns=[*KEYS, *ARMS, *MASKS])
    if not all(forecast.schema[k].is_integer() for k in KEYS):
        raise ValueError("Candidate keys must be integers")
    forecast = forecast.with_columns(pl.col(KEYS).cast(pl.Int64)).sort(KEYS)
    if not forecast.select(KEYS).equals(expected.select(KEYS)):
        raise ValueError("Prediction keys differ from the 662210 unique official held keys")
    if not all(forecast.schema[n].is_numeric() and forecast[n].is_finite().fill_null(False).all() for n in ARMS):
        raise ValueError("Expected finite candidate scores")
    if any(forecast.schema[k] != pl.Boolean or forecast[k].null_count() for k in MASKS):
        raise ValueError("Eligibility flags must be non-null booleans")
    raw = (
        pl.scan_parquet(sorted((VAL / "impressions").glob("*.parquet")))
        .filter(pl.col("timestamp") > FIT_END)
        .select("feed_id", "user_id", "timestamp").sort("feed_id").collect()
    )
    feed = raw["feed_id"].to_numpy().astype(np.int64)
    users = np.where(raw["user_id"] > 0, raw["user_id"].to_numpy(), -feed - 1)
    np.testing.assert_array_equal(meta["feed_id"], feed)
    np.testing.assert_array_equal(meta["tuning"], raw["timestamp"] <= TUNE_END)
    np.testing.assert_array_equal(meta["user_cluster"], users)
    if len(expected) != 662210 or (meta["tuning"].sum(), (~meta["tuning"]).sum()) != (2069, 4811):
        raise ValueError("Unexpected official held sample size")
    return expected, forecast, meta, base.astype(np.int64), base_ndcg, hashes


def oracle_orders(r02, labels, eligible, starts, sizes):
    """Two labeled ceilings preserving the order of all ineligible rows."""
    occupied, free_head = r02.copy(), r02.copy()
    for start, size in zip(starts, sizes, strict=True):
        rows = slice(start, start + size)
        base, mask, y = r02[rows], eligible[rows], labels[rows]
        selected = np.flatnonzero(mask)
        if not y[selected].any():
            continue
        order = selected[np.lexsort((-base[selected], -y[selected].astype(np.int64)))]
        occupied[start + order] = np.sort(base[selected])[::-1]
        order = np.lexsort((-base, -(mask & (y == 1)).astype(np.int64)))
        free_head[start + order] = np.arange(size, 0, -1)
    return occupied, free_head


def report(path, out):
    expected, forecast, meta, r02, base_ndcg, hashes = inputs(path)
    feed, item, labels = (expected[c].to_numpy() for c in [*KEYS, "target"])
    ids, starts, sizes = np.unique(feed, return_index=True, return_counts=True)
    np.testing.assert_array_equal(ids, meta["feed_id"])
    n = np.repeat(sizes, sizes)
    users = meta["user_cluster"].to_numpy()
    early = meta["tuning"].to_numpy()
    ranks = {"r02": r02, **{s: ordinal(feed, item, forecast[s].cast(pl.Float64)).astype(np.int64) for s in ARMS}}
    position = {s: n + 1 - r for s, r in ranks.items()}
    # For odd feed sizes the actual median candidate is excluded from the lower half.
    deep = 2 * position["r02"] > n + 1
    supported = forecast["supported"].to_numpy()
    target_region = forecast["target_region"].to_numpy()
    regions = {
        "all": np.ones(len(feed), dtype=bool), "supported": supported,
        "target_region": target_region, "supported_target_region": target_region & supported,
        "target_region_below_top10": target_region & (position["r02"] > 10),
        "supported_target_region_below_top10": target_region & supported & (position["r02"] > 10),
        "r02_lower_half": deep, "supported_target_region_lower_half": target_region & supported & deep,
    }
    ceiling_arms = {}
    for region in ["supported", "supported_target_region", "target_region_below_top10",
                   "supported_target_region_below_top10", "supported_target_region_lower_half"]:
        a, b = oracle_orders(r02, labels, regions[region], starts, sizes)
        ceiling_arms[f"{region}_occupied"] = a
        ceiling_arms[f"{region}_free_head"] = b
    scores = {}
    for arm, rank in {**ranks, **ceiling_arms}.items():
        check, scores[arm] = per_feed_ndcg(feed, labels, rank)
        np.testing.assert_array_equal(ids, check)
    np.testing.assert_allclose(scores["r02"], base_ndcg, atol=1e-12, rtol=0)
    positives = np.add.reduceat(labels, starts, dtype=np.int64)
    ideal = np.r_[0., (1 / np.log2(np.arange(sizes.max()) + 2)).cumsum()][positives]
    idcg = np.repeat(ideal, sizes)
    waves = {}
    for wave, take in (("early", early), ("late", ~early)):
        rows = np.repeat(take, sizes)
        total_feeds = int(take.sum())
        for name, rank in ranks.items():
            independent = ranking_metrics(feed[rows], labels[rows], rank[rows])
            assert independent["groups"] == total_feeds
            np.testing.assert_allclose(independent["ndcg"], scores[name][take].mean(), atol=1e-12, rtol=0)
        movement = {}
        population = {}
        for region, can in regions.items():
            mask = rows & can
            population[region] = {
                "rows": int(mask.sum()), "positives": int(labels[mask].sum()),
                "feeds_with_rows": int(np.logical_or.reduceat(can, starts)[take].sum()),
                "feeds_with_positive": int(np.logical_or.reduceat(can & (labels == 1), starts)[take].sum()),
            }
            movement[region] = {}
            for name in ["signal", "control", "support", "dose"]:
                old, new = position["r02"], position[name]
                changed = (old != new) & mask
                metric = positive_moves(mask, labels, old, new, idcg, total_feeds)
                metric["net_contribution_to_full_ndcg"] = sum(metric["mean_ndcg_delta_from_previous_position_band"])
                metric["positives_entering_upper_half"] = int(
                    (mask & (labels == 1) & deep & (2 * new < n + 1)).sum()
                )
                metric["feeds_changed"] = int(np.logical_or.reduceat(changed, starts).sum())
                metric["candidates_changed"] = int(changed.sum())
                metric["first_place_changes"] = int((changed & (old == 1)).sum())
                movement[region][name] = metric
        for arm in ["signal", "control", "support", "dose"]:
            np.testing.assert_allclose(
                movement["all"][arm]["net_contribution_to_full_ndcg"],
                (scores[arm] - base_ndcg)[take].mean(), atol=1e-12, rtol=0,
            )
        ceilings = {s: float((scores[s] - base_ndcg)[take].mean()) for s in ceiling_arms}
        oracle_choice = np.maximum(scores["signal"][take] - base_ndcg[take], 0.)
        ceilings["choose_r02_or_signal_per_feed"] = float(oracle_choice.mean())
        if min(ceilings.values()) < -1e-12:
            raise ValueError("Oracle decreased NDCG")
        waves[wave] = {
            "feeds": total_feeds, "ndcg": {s: float(scores[s][take].mean()) for s in ranks},
            "contrasts": {f"{a}_vs_{b}": paired_bootstrap((scores[a] - scores[b])[take], users[take]) for a, b in PAIRS},
            "coverage": population, "movement_vs_r02": movement, "oracle_delta_vs_r02": ceilings,
        }
    out.mkdir(exist_ok=True, parents=True)
    per_feed = out / "per_feed.parquet"
    meta.select("feed_id", "user_cluster", "tuning").with_columns(
        pl.Series("candidates", sizes), pl.Series("positives", positives),
        *(pl.Series(arm, val) for arm, val in scores.items()),
    ).write_parquet(per_feed)
    result = {
        "waves": waves, "primary": ["signal_vs_r02", "signal_vs_control", "signal_vs_support"],
        "candidate_ties": "Descending forecast score then ascending item ID",
        "depth": "Below median of within-feed r02 positions 1..N with rank 1 first",
        "oracle_occupied": "Reorder eligible rows by their actual positive label only in occupied slots",
        "oracle_free_head": "Promote eligible positives to the head, preserving original r02 order within promoted and remaining items",
        "oracle_choose_r02_or_signal_per_feed": "Select the better of the two fixed complete orders using the actual labels in each feed",
        "movement_contribution": "Sum of DCG discount changes of positives in designated rows divided by original feed IDCG and averaged over all feeds in wave",
        "hashes": {**hashes, "predictions": digest(path), "per_feed": digest(per_feed), "evaluator": digest(Path(__file__))},
    }
    (out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return waves


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    for name, wave in report(args.predictions, args.output).items():
        print(name, wave["ndcg"], wave["oracle_delta_vs_r02"], flush=True)
