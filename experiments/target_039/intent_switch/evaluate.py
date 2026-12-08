"""Replay frozen full-feed predictions for the directed shopping-state experiment."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from evaluate import ranking_metrics
from experiments.neural_fulltrain_20261117.compare import digest, ordinal, paired_bootstrap, per_feed_ndcg
from experiments.target_039.intent_switch.matches import matched_choices
from experiments.target_039.production_policy_distillation.within_route.measure import load_reference

KEYS = ("feed_id", "item_id")
ARMS = ("signal", "reverse", "history")
DEFAULT = Path("/tmp/avito-intent-switch/predictions.parquet")


def read_predictions(path):
    table = pl.read_parquet(path, columns=[*KEYS, "r02_rank", *ARMS, "available"]).sort(KEYS)
    if table.null_count().to_numpy().any() or table.schema["available"] != pl.Boolean:
        raise ValueError("Incomplete predictions or invalid coverage flag")
    if not all(table.schema[k].is_integer() for k in (*KEYS, "r02_rank")):
        raise ValueError("Integer keys and original ranks required")
    if not all(table.schema[k].is_numeric() and table[k].is_finite().all() for k in ARMS):
        raise ValueError("Expected a finite score for every arm and candidate")
    return table.with_columns(pl.col(*KEYS, "r02_rank").cast(pl.Int64))


def replay(table, reference):
    expected, meta, base_order, baseline_ndcg, _, hashes = reference
    if not table.select(KEYS).equals(expected.select(KEYS)):
        raise ValueError("Frozen predictions do not contain the complete set of official keys")
    feed, item, y = (expected[k].to_numpy() for k in (*KEYS, "target"))
    groups, starts, sizes = np.unique(feed, return_index=True, return_counts=True)
    np.testing.assert_array_equal(groups, meta["feed_id"])
    size_rows = np.repeat(sizes, sizes)
    ranks = {"r02": table["r02_rank"].to_numpy()}
    np.testing.assert_array_equal(ranks["r02"], size_rows + 1 - base_order)
    for arm in ARMS:
        order = ordinal(feed, item, table[arm].to_numpy().astype(np.float64))
        ranks[arm] = size_rows + 1 - order.astype(np.int64)

    ndcg, first_id, first_target, top10 = {}, {}, {}, {}
    for arm, rank in ranks.items():
        ids, ndcg[arm] = per_feed_ndcg(feed, y, -rank)
        np.testing.assert_array_equal(ids, groups)
        top = rank == 1
        np.testing.assert_array_equal(feed[top], groups)
        first_id[arm], first_target[arm] = item[top], y[top]
        top10[arm] = np.add.reduceat((rank <= 10) * y, starts, dtype=np.int64)
    np.testing.assert_allclose(ndcg["r02"], baseline_ndcg, rtol=0, atol=1e-12)
    early = meta["tuning"].to_numpy()
    np.testing.assert_array_equal(expected["tuning"], np.repeat(early, sizes))
    users = meta["user_cluster"].to_numpy()
    available = table["available"].to_numpy()
    waves = {}
    for wave, mask in (("early", early), ("late", ~early)):
        rows = np.repeat(mask, sizes)
        contrasts = {}
        for test, control in [(arm, "r02") for arm in ARMS] + [("signal", "reverse"), ("signal", "history")]:
            delta = (ndcg[test] - ndcg[control])[mask]
            delta[np.abs(delta) < 1e-14] = 0.
            z = paired_bootstrap(delta, users[mask])
            z["neutral_feeds"] = int(np.sum(delta == 0))
            changed = first_id[test][mask] != first_id[control][mask]
            top_delta = first_target[test][mask].astype(int) - first_target[control][mask]
            z["top1"] = {"changed": int(changed.sum()), "fixed": int(np.sum(top_delta > 0)),
                         "spoiled": int(np.sum(top_delta < 0)),
                         "same_target_among_changed": int(np.sum(changed & (top_delta == 0)))}
            up = rows & (ranks[test] <= 10) & (ranks[control] > 10)
            down = rows & (ranks[test] > 10) & (ranks[control] <= 10)
            if up.sum() != down.sum():
                raise ValueError("Invalid changes across the top-ten boundary")
            z["top10"] = {"new_slots": int(up.sum()), "positives_in": int(y[up].sum()),
                           "positives_out": int(y[down].sum())}
            contrasts[f"{test}_vs_{control}"] = z
        for arm, rank in ranks.items():
            check = ranking_metrics(feed[rows], y[rows], -rank[rows])
            np.testing.assert_allclose(check["ndcg"], ndcg[arm][mask].mean(), rtol=0, atol=1e-12)
        waves[wave] = {
            "feeds": int(mask.sum()), "candidates": int(rows.sum()), "positives": int(y[rows].sum()),
            "available_feeds": int(np.logical_or.reduceat(available, starts)[mask].sum()),
            "available_candidates": int(available[rows].sum()), "available_positives": int(y[rows & available].sum()),
            "ndcg": {arm: float(values[mask].mean()) for arm, values in ndcg.items()},
            "contrasts": contrasts,
            "oracle_signal_or_r02_delta": float(np.maximum(ndcg["signal"] - ndcg["r02"], 0)[mask].mean()),
        }
    per = meta.select("feed_id", "tuning", "user_cluster").with_columns(
        pl.Series("size", sizes), pl.Series("available_rows", np.add.reduceat(available.astype(int), starts)),
        *[pl.Series(arm, values) for arm, values in ndcg.items()],
        *[pl.Series(arm+"_top1_id", values) for arm, values in first_id.items()],
        *[pl.Series(arm+"_top1_target", values) for arm, values in first_target.items()],
        *[pl.Series(arm+"_top10_positives", values) for arm, values in top10.items()],
    )
    return waves, per, dict(hashes)


def evaluate(path, out, features):
    table = read_predictions(path)
    ref = load_reference()
    waves, per, hashes = replay(table, ref)
    pairs = matched_choices(table, ref[0], ref[1], features)
    out.mkdir(exist_ok=True, parents=True)
    per_path = out/"per_feed.parquet"
    per.write_parquet(per_path)
    hashes.update(predictions=digest(path), features=digest(features), per_feed=digest(per_path),
                  evaluator=digest(Path(__file__)), matches=digest(HERE/"matches.py"))
    report = {"metric": "Full-list NDCG on every feed; ties in predicted scores are broken by ascending item_id.",
              "waves": waves, "matched_choices": pairs, "sha256": hashes}
    (out/"results.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return waves


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, nargs="?", default=DEFAULT)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--features", type=Path, default=DEFAULT.parent/"features.parquet")
    args = parser.parse_args()
    for wave, results in evaluate(args.predictions, args.output, args.features).items():
        print(wave, results["ndcg"], results["contrasts"]["signal_vs_r02"])
