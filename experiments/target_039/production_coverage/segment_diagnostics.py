"""Exploratory width-band analysis of completed coverage outputs on reused validation."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest

N_DRAWS = 50_000
SEED = 20261119
CONTRASTS = (
    ("wide_P", "repeat_P"),
    ("preserve_sid_wide_P", "preserve_sid_repeat_P"),
    ("preserve_sid_wide_P", "sid"),
    ("preserve_sid_repeat_P", "sid"),
    ("wide_R", "repeat_R"),
    ("wide_R", "r_only_R"),
    ("repeat_R", "r_only_R"),
    ("preserve_sid_wide_R", "preserve_sid_repeat_R"),
    ("preserve_sid_wide_R", "preserve_sid_r_only_R"),
    ("preserve_sid_repeat_R", "preserve_sid_r_only_R"),
    ("preserve_sid_wide_R", "sid"),
    ("preserve_sid_repeat_R", "sid"),
    ("preserve_sid_r_only_R", "sid"),
)


def cluster_distribution(delta, user_clusters):
    labels, group = np.unique(user_clusters, return_inverse=True)
    sizes = np.bincount(group)
    totals = np.stack([np.bincount(group, weights=x) for x in delta.T], axis=1)
    rng = np.random.default_rng(SEED)
    values = np.empty((N_DRAWS, len(CONTRASTS)))
    for first in range(0, N_DRAWS, 256):
        end = min(first + 256, N_DRAWS)
        picks = rng.integers(len(labels), size=(end - first, len(labels)))
        values[first:end] = totals[picks].sum(axis=1) / sizes[picks].sum(axis=1, keepdims=True)
    return values, len(labels)


def run(download, raw_val):
    report_path = download / "comparison/report.json"
    per_feed_path = download / "comparison/per_feed.parquet"
    report = json.loads(report_path.read_text())
    per_feed_sha = digest(per_feed_path)
    if (report["fit_end"], report["tune_end"]) != (1790110848, 1790233728):
        raise ValueError("Unexpected validation chronology")
    if report["state"] != "completed" or report["per_feed_sha256"] != per_feed_sha:
        raise ValueError("Downloaded per-feed output does not match the completed report")
    per_feed = pl.read_parquet(per_feed_path).sort("feed_id")
    raw = (
        pl.scan_parquet(sorted((raw_val / "impressions").glob("*.parquet")))
        .filter(pl.col("timestamp") > report["fit_end"])
        .select(pl.col("feed_id").cast(pl.Int64), "user_id", "timestamp",
                pl.col("item_id").list.len().alias("n_candidates"))
        .with_columns(
            (pl.col("timestamp") <= report["tune_end"]).alias("tuning"),
            pl.when(pl.col("user_id") > 0).then(pl.col("user_id").cast(pl.Int64))
            .otherwise(-pl.col("feed_id") - 1).alias("user_cluster"),
        )
        .sort("feed_id").collect()
    )
    if not raw.equals(per_feed.select(raw.columns)):
        raise ValueError("Downloaded feed metadata differ from official chronology or candidate counts")
    early = raw["tuning"].to_numpy()
    widths = raw["n_candidates"].to_numpy()
    clusters = raw["user_cluster"].to_numpy()
    bands = {"short": widths <= 50, "sid": (widths >= 51) & (widths <= 119), "long": widths >= 120}
    if (early.sum(), (~early).sum()) != (2_069, 4_811) or not np.array_equal(
        bands["sid"], per_feed["sid_active"].to_numpy()
    ):
        raise ValueError("Unexpected holdout or SID roster")

    deltas = np.stack([(per_feed[a] - per_feed[b]).to_numpy() for a, b in CONTRASTS], axis=1)
    family = len(CONTRASTS) * len(bands) * 2
    rows = []
    for wave, times in (("early", early), ("late", ~early)):
        for band, inside in bands.items():
            selected = times & inside
            delta = deltas[selected]
            observed = delta.mean(axis=0)
            boot, cluster_count = cluster_distribution(delta, clusters[selected])
            p = (1 + (np.abs(boot - observed) >= np.abs(observed)).sum(axis=0)) / (N_DRAWS + 1)
            ci = np.quantile(boot, [.025, .975], axis=0)
            joint = np.quantile(boot, [.025 / family, 1 - .025 / family], axis=0)
            for j, (a, b) in enumerate(CONTRASTS):
                rows.append({
                    "name": f"{a} vs {b}", "wave": wave, "band": band, "feeds": int(selected.sum()),
                    "clusters": cluster_count, "ndcg_a": float(per_feed[a].to_numpy()[selected].mean()),
                    "ndcg_b": float(per_feed[b].to_numpy()[selected].mean()), "delta": float(observed[j]),
                    "ci": ci[:, j].tolist(), "ci_fwer": joint[:, j].tolist(), "p": float(p[j]),
                    "wins": int((delta[:, j] > 0).sum()), "losses": int((delta[:, j] < 0).sum()),
                })
    p = np.array([row["p"] for row in rows])
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.maximum.accumulate(p[order] * np.arange(family, 0, -1)).clip(0, 1)
    for row, value in zip(rows, adjusted, strict=True):
        row["holm"] = float(value)
    return {
        "status": "Exploratory segment analysis of the completed pilot on reused held dates",
        "source_sha256": {"report": digest(report_path), "per_feed": per_feed_sha},
        "family": family,
        "bootstrap_samples": N_DRAWS,
        "bootstrap_seed": SEED,
        "procedure": "Two-sided centered paired user-cluster bootstrap; Holm p-values and Bonferroni percentile CIs across the full family",
        "results": rows,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--download", type=Path, required=True)
    cli.add_argument("--raw-val", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    report = run(args.download, args.raw_val)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
