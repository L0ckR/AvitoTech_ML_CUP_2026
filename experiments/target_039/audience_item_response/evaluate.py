"""Evaluate fixed whole-feed audience-response forecasts on the archived randomized waves."""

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
from experiments.neural_fulltrain_20261117.compare import (
    digest, ordinal, paired_bootstrap, per_feed_ndcg,
)
from experiments.target_039.production_policy_distillation.within_route.measure import (
    FIT_END, TUNE_END, VAL, load_reference,
)

KEYS = ["feed_id", "item_id"]
ARMS = ("signal", "control")
SENSITIVITY = ("fixed_signal", "fixed_control")
BANDS = ["1", "2-5", "6-10", "11-30", "31+"]


def checked_inputs(path):
    expected, meta, base, base_ndcg, sid, hashes = load_reference()
    forecasts = pl.read_parquet(path, columns=[*KEYS, *ARMS, *SENSITIVITY])
    if not all(forecasts.schema[k].is_integer() for k in KEYS):
        raise ValueError("Forecast candidate keys must be integer IDs")
    forecasts = forecasts.with_columns(pl.col(KEYS).cast(pl.Int64)).sort(KEYS)
    if not expected.select(KEYS).equals(forecasts.select(KEYS)):
        raise ValueError("Forecasts must cover exactly every official held candidate once")
    if not all(forecasts.schema[s].is_numeric() and
               forecasts[s].is_finite().fill_null(False).all() for s in (*ARMS, *SENSITIVITY)):
        raise ValueError("All forecast scores must be finite and non-null")
    raw = (
        pl.scan_parquet(sorted((VAL / "impressions").glob("*.parquet")))
        .filter(pl.col("timestamp") > FIT_END)
        .select(pl.col("feed_id").cast(pl.Int64), "user_id", "timestamp")
        .sort("feed_id").collect()
    )
    np.testing.assert_array_equal(meta["feed_id"], raw["feed_id"])
    np.testing.assert_array_equal(meta["tuning"], raw["timestamp"] <= TUNE_END)
    users = np.where(raw["user_id"] > 0, raw["user_id"].to_numpy(), -raw["feed_id"].to_numpy() - 1)
    np.testing.assert_array_equal(meta["user_cluster"], users)
    if (meta["tuning"].sum(), (~meta["tuning"]).sum()) != (2069, 4811):
        raise ValueError("Unexpected randomized wave sizes")
    return expected, forecasts, meta, base, base_ndcg, sid, hashes


def positive_moves(mask, target, source, destination, idcg, wave_size):
    selected = mask & (target == 1)
    before, after = source[selected], destination[selected]
    old_band, new_band = (np.searchsorted([1, 5, 10, 30], x) for x in (before, after))
    difference = (1 / np.log2(1 + after) - 1 / np.log2(1 + before)) / idcg[selected]
    return {
        "bands": BANDS,
        "counts_from_row_band_to_column_band":
            np.bincount(5 * old_band + new_band, minlength=25).reshape(5, 5).tolist(),
        "positives_promoted": int((after < before).sum()),
        "positives_demoted": int((after > before).sum()),
        "positives_unchanged": int((after == before).sum()),
        "positives_entering_top10": int(((before > 10) & (after <= 10)).sum()),
        "positives_leaving_top10": int(((before <= 10) & (after > 10)).sum()),
        "mean_ndcg_delta_from_previous_position_band":
            (np.bincount(old_band, weights=difference, minlength=5) / wave_size).tolist(),
    }


def measure(path, destination):
    expected, forecasts, meta, baseline, base_ndcg, sid, hashes = checked_inputs(path)
    feed, item, y = (expected[col].to_numpy() for col in [*KEYS, "target"])
    ids, starts, sizes = np.unique(feed, return_index=True, return_counts=True)
    np.testing.assert_array_equal(meta["feed_id"], ids)
    repeated_sizes = np.repeat(sizes, sizes)
    positives = np.add.reduceat(y, starts, dtype=np.int64)
    ideal_dcg = np.r_[0., np.cumsum(1 / np.log2(np.arange(sizes.max()) + 2))]
    idcg = np.repeat(ideal_dcg[positives], sizes)
    ranks = {"r02": baseline.astype(np.int64)}
    for arm in (*ARMS, *SENSITIVITY):
        ranks[arm] = ordinal(feed, item, forecasts[arm].cast(pl.Float64)).astype(np.int64)
    scores = {"r02": base_ndcg, "sid": sid}
    gate = meta["sid_active"].to_numpy()
    for arm in ARMS:
        locked = np.where(ranks["r02"] == repeated_sizes, repeated_sizes + 1, ranks[arm])
        ranks[f"{arm}_r02_first_locked"] = ordinal(feed, item, locked).astype(np.int64)
    for arm, rank in ranks.items():
        ranked_ids, scores[arm] = per_feed_ndcg(feed, y, rank)
        np.testing.assert_array_equal(ranked_ids, ids)
    np.testing.assert_allclose(scores["r02"], base_ndcg, atol=1e-12, rtol=0)
    for arm in ARMS:
        scores[f"gated_{arm}"] = np.where(gate, sid, scores[arm])
    positions = {arm: repeated_sizes + 1 - rank for arm, rank in ranks.items()}
    early = meta["tuning"].to_numpy()
    users = meta["user_cluster"].to_numpy()
    pairs = [
        ("signal", "r02"), ("signal", "control"), ("control", "r02"),
        ("fixed_signal", "r02"), ("fixed_control", "r02"), ("fixed_signal", "fixed_control"),
        ("signal_r02_first_locked", "r02"), ("signal_r02_first_locked", "control_r02_first_locked"),
        ("gated_signal", "sid"), ("gated_signal", "gated_control"),
    ]
    waves = {}
    for name, held in (("early", early), ("late", ~early)):
        mask = np.repeat(held, sizes)
        n = int(held.sum())
        for arm in ranks:
            official = ranking_metrics(feed[mask], y[mask], ranks[arm][mask])
            np.testing.assert_allclose(scores[arm][held].mean(), official["ndcg"], atol=1e-12, rtol=0)
            if official["groups"] != n:
                raise ValueError("Direct metric evaluated incomplete feeds")
        movement = {}
        for arm, comparator in (("signal", "r02"), ("signal", "control"), ("fixed_signal", "r02")):
            source, dest = positions[comparator], positions[arm]
            changed = (source != dest)
            moves = positive_moves(mask, y, source, dest, idcg, n)
            moves["feeds_order_changed"] = int(np.logical_or.reduceat(changed, starts)[held].sum())
            moves["feeds_first_item_changed"] = int((mask & (source == 1) & changed).sum())
            moves["candidates_moved"] = int((mask & changed).sum())
            moves["candidates_moved_between_nonfirst_positions"] = int(
                (mask & changed & (source > 1) & (dest > 1)).sum()
            )
            np.testing.assert_allclose(
                sum(moves["mean_ndcg_delta_from_previous_position_band"]),
                (scores[arm] - scores[comparator])[held].mean(), atol=1e-12, rtol=0,
            )
            movement[f"{arm}_vs_{comparator}"] = moves
        waves[name] = {
            "feeds": n, "candidates": int(mask.sum()), "positives": int(y[mask].sum()),
            "preserved_sid_feeds": int((gate & held).sum()),
            "ndcg": {arm: float(value[held].mean()) for arm, value in scores.items()},
            "contrasts": {
                f"{a}_vs_{b}": paired_bootstrap((scores[a] - scores[b])[held], users[held])
                for a, b in pairs
            },
            "movement": movement,
        }
    destination.mkdir(parents=True, exist_ok=True)
    per_feed_file = destination / "per_feed.parquet"
    meta.select("feed_id", "user_cluster", "tuning", "sid_active").with_columns(
        pl.Series("candidates", sizes), pl.Series("positives", positives),
        *[pl.Series(arm, value) for arm, value in scores.items()],
    ).write_parquet(per_feed_file)
    report = {
        "primary": ["signal_vs_r02", "signal_vs_control"],
        "fixed_weight_sensitivity": ["fixed_signal_vs_r02", "fixed_signal_vs_fixed_control", "fixed_control_vs_r02"],
        "coverage": "All 662210 official held keys, exactly once. No feed/row exclusions.",
        "ranking": "Descending forecast score in its input precision, then ascending item ID. "
                   "The submitted ranking is an exactly represented float32 ordinal.",
        "sid_diagnostic": "Preserve the archived SID blend on feeds of length 51 through 119 inclusive. "
                          "Use the full new ranking elsewhere.",
        "first_locked_diagnostic": "Keep the r02 winner in first place, then sort all remaining items by arm.",
        "chronology": {"fit_end_inclusive": FIT_END, "early_end_inclusive": TUNE_END},
        "waves": waves,
        "sha256": {**hashes, "predictions": digest(path), "per_feed": digest(per_feed_file),
                   "evaluator": digest(Path(__file__))},
    }
    (destination / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return waves


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    for wave, result in measure(args.predictions, args.output).items():
        print(wave, result["ndcg"], flush=True)
