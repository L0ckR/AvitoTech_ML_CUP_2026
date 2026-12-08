"""Compare a fixed induced-ranker ensemble to the current SID policy by feed shape."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.neural_fulltrain_20261117.compare import digest, paired_bootstrap

RAW = Path("/tmp/avito-model-plan/real_val/impressions")
FIT_END = 1790110848
TUNE_END = 1790233728
REGIONS = (
    ("candidates", 5, 50),
    ("candidates", 51, 119),
    ("candidates", 120, 301),
    ("history", 0, 64),
    ("history", 65, 199),
    ("history", 200, 256),
)


def positive_p(delta, users, draws=4999):
    _, inverse = np.unique(users, return_inverse=True)
    cluster_values = np.bincount(inverse, weights=delta)
    observed = cluster_values.sum()
    rng = np.random.default_rng(20261119)
    exceed = 0
    for start in range(0, draws, 128):
        count = min(128, draws - start)
        signs = rng.integers(0, 2, size=(count, len(cluster_values)), dtype=np.int8) * 2 - 1
        exceed += int(np.sum(signs @ cluster_values >= observed - 1e-12))
    return (exceed + 1) / (draws + 1)


def run(args):
    score = pl.read_parquet(args.per_feed).sort("feed_id")
    shape = (
        pl.scan_parquet(sorted(args.impressions.glob("*.parquet")))
        .filter(pl.col("timestamp") > FIT_END)
        .select("feed_id", "user_id", "timestamp", pl.col("item_id").list.len().alias("candidates"),
                pl.col("history__item_id").list.len().alias("history"))
        .sort("feed_id").collect()
    )
    if len(score) != 6880 or not score["feed_id"].equals(shape["feed_id"]):
        raise ValueError("The archive and the official evaluation feed keys differ")
    if "timestamp" in score and not score["timestamp"].equals(shape["timestamp"]):
        raise ValueError("Timestamps differ between the original result and metadata")
    ids, users, timestamps = (shape[key].to_numpy() for key in ("feed_id", "user_id", "timestamp"))
    cluster = np.where(users > 0, users, -1 - ids.astype(np.int64))
    early = timestamps <= TUNE_END
    if (int(early.sum()), int((~early).sum())) != (2069, 4811):
        raise ValueError("Unexpected chronological evaluation feeds")
    baseline, candidate = (score[k].to_numpy() for k in (args.baseline, args.candidate))
    if any(not np.isfinite(v).all() or (v < -1e-12).any() or (v > 1 + 1e-12).any() for v in (baseline, candidate)):
        raise ValueError("The comparisons must contain finite per-feed NDCG")
    records = []
    for axis, low, high in REGIONS:
        sizes = shape[axis].to_numpy()
        region = (sizes >= low) & (sizes <= high)
        waves = {}
        for name, wave in (("early", early), ("late", ~early)):
            at = region & wave
            if not at.any():
                raise ValueError("A fixed segment is missing")
            difference = candidate[at] - baseline[at]
            waves[name] = {
                "current_ndcg": float(baseline[at].mean()), "candidate_ndcg": float(candidate[at].mean()),
                "paired": paired_bootstrap(difference, cluster[at]),
                "p_one_sided": positive_p(difference, cluster[at]),
            }
        records.append({"axis": axis, "min": low, "max": high, "waves": waves,
                        "p_positive_in_both_waves": max(v["p_one_sided"] for v in waves.values())})
    adjusted = 0
    for rank, row in enumerate(sorted(records, key=lambda r: r["p_positive_in_both_waves"])):
        adjusted = max(adjusted, min(1.0, (len(records) - rank) * row["p_positive_in_both_waves"]))
        row["p_holm"] = adjusted
    print(json.dumps({"comparisons": [(r["axis"], r["min"], r["max"], r["p_holm"]) for r in records]}))
    return {
        "candidate_column": args.candidate, "baseline_column": args.baseline,
        "per_feed_sha256": digest(args.per_feed), "segments": records,
        "scope": "Descriptive diagnostics on the already-used randomized waves, no submission selection.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-feed", type=Path, required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--baseline", default="incumbent")
    parser.add_argument("--impressions", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    opts.output.write_text(json.dumps(run(opts), indent=2, allow_nan=False) + "\n")
