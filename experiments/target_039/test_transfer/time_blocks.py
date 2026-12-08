"""Describe how already measured effects vary across UTC hour blocks."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
SID = ROOT / "experiments/sid_next_item/segments/history-val.parquet"
DEPTH = Path("/tmp/avito-fulltrain/target-039-results/depth-039/comparison/per_feed.parquet")
INTERACTION = ROOT / "solution/target-039-late-interaction/per_feed.parquet"


def describe(part, treatment, control):
    hour = part.with_columns(
        (pl.col("timestamp").cast(pl.Int64) // 3600 * 3600).alias("hour"),
        (pl.col(treatment) - pl.col(control)).alias("delta"),
    ).group_by("hour").agg(pl.len().alias("feeds"), pl.col("delta").sum()).sort("hour")
    count, delta = (hour[key].to_numpy() for key in ("feeds", "delta"))
    sample = np.random.default_rng(223).integers(len(hour), size=(20_000, len(hour)))
    draws = delta[sample].sum(axis=1) / count[sample].sum(axis=1)
    omitted_hour = (delta.sum() - delta) / (count.sum() - count)
    return {
        "delta_ndcg": float(delta.sum() / count.sum()),
        "utc_hour_bootstrap_ci95": np.quantile(draws, [.025, .975]).tolist(),
        "minimum_and_maximum_delta_without_one_hour": [float(omitted_hour.min()), float(omitted_hour.max())],
        "hours": len(hour),
        "positive_hours": int((delta > 0).sum()),
        "hourly": [
            {"start_utc": datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(),
             "feeds": n, "mean_delta_ndcg": d / n}
            for ts, n, d in hour.iter_rows()
        ],
    }


def measure():
    keys = ["feed_id", "timestamp", "tuning"]
    sid = pl.read_parquet(SID).sort("feed_id")
    depth = pl.read_parquet(DEPTH).sort("feed_id")
    interaction = pl.read_parquet(INTERACTION).sort("feed_id")
    if not sid.select(keys).equals(depth.select(keys)) or not sid.select(keys).equals(interaction.select(keys)):
        raise ValueError("Time and feed metadata disagree across the archive")
    combined = sid.select(*keys, "r02").with_columns(
        pl.Series("sid", np.where(sid["slate_size"].is_between(51, 119), sid["deployment_behavioral"], sid["r02"])),
        interaction["long"], interaction["sid_broad"],
    )
    np.testing.assert_allclose(combined["sid"], interaction["sid"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        combined["long"], np.where(sid["slate_size"] >= 120, depth["ensemble_depth2"], combined["sid"]),
        rtol=0, atol=1e-12,
    )
    pairs = (("sid", "r02"), ("long", "sid"), ("sid_broad", "sid"))
    return {
        "scope": "Hourly robustness on already used slices from one calendar day in Moscow; no independent dates.",
        "results": {
            split: {f"{a}_vs_{b}": describe(combined.filter(pl.col("tuning") == flag), a, b) for a, b in pairs}
            for split, flag in (("tuning", True), ("late", False))
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(measure(), indent=2, allow_nan=False) + "\n")
