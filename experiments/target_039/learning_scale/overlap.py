"""Attribute the heldout gain to overlap with users and items from the added period."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import paired_bootstrap

FIT_END = 1790110848
CUTOFF = 1790254208
RAW = Path("/tmp/avito-model-plan/real_val/impressions")


def partition(metadata):
    scan = pl.scan_parquet(sorted(metadata.glob("*.parquet"))).select("feed_id", "item_id", "user_id", "timestamp", "target")
    added = scan.filter(pl.col("timestamp").is_between(FIT_END, CUTOFF, closed="right"))
    held = scan.filter(pl.col("timestamp") > CUTOFF)
    users = added.filter(pl.col("user_id") > 0).select("user_id").unique()
    items = added.select("item_id").explode("item_id").filter(pl.col("item_id") > 0).unique()
    repeated_users = held.join(users, on="user_id", how="semi").select("feed_id")
    repeated_items = held.select("feed_id", "item_id").explode("item_id").join(items, on="item_id", how="semi").select("feed_id").unique()
    return (held.select("feed_id", "timestamp", pl.col("item_id").list.len().alias("length"),
                        pl.col("target").list.sum().alias("positives"))
            .join(repeated_users.with_columns(pl.lit(True).alias("user_seen")), on="feed_id", how="left", validate="1:1")
            .join(repeated_items.with_columns(pl.lit(True).alias("item_seen")), on="feed_id", how="left", validate="1:1")
            .with_columns(pl.col("user_seen", "item_seen").fill_null(False)).sort("feed_id").collect())


def audit(meta, scores):
    case = scores.select("feed_id", "timestamp").with_columns(pl.col("feed_id").cast(pl.Int64))
    if len(meta) != 2396 or not case.equals(meta.select("feed_id", "timestamp").with_columns(pl.col("feed_id").cast(pl.Int64))):
        raise ValueError("Scores and official 2,396-feed suffix have different coverage")
    delta = (scores["full_max"] - scores["old_7543"]).to_numpy()
    relative_to_r02 = (scores["full_max"] - scores["r02"]).to_numpy()
    group = scores["user_cluster"].to_numpy()
    results = {}
    for name in ("user_seen", "item_seen"):
        seen = meta[name].to_numpy()
        results[name] = {}
        for label, mask in (("absent_from_added_period", ~seen), ("present_in_added_period", seen)):
            if len(np.unique(group[mask])) < 2:
                result = {"delta_ndcg": float(delta[mask].mean()) if mask.any() else None, "ci95": None}
            else:
                result = paired_bootstrap(delta[mask], group[mask])
            result["feeds"] = int(mask.sum())
            result["contribution_to_all_suffix"] = float(delta[mask].sum() / len(delta))
            results[name][label] = result
    length, positives = (meta[label].to_numpy() for label in ("length", "positives"))
    segments = {
        "length_up_to_50": length <= 50,
        "length_51_119": (length > 50) & (length < 120),
        "length_120_plus": length >= 120,
        "single_positive": positives == 1,
        "multiple_positives": positives > 1,
    }
    breakdown = {
        label: {"feeds": int(mask.sum()), "vs_control": paired_bootstrap(delta[mask], group[mask]),
                "vs_r02": paired_bootstrap(relative_to_r02[mask], group[mask]),
                "contribution_to_all_suffix": float(delta[mask].sum() / len(delta))}
        for label, mask in segments.items()
    }
    return {
        "scope": "Exploratory fixed overlap partitions on the previously measured late suffix",
        "contrast": "full 12,027 minus old 7,543; mean per-feed NDCG across two readout seeds",
        "definitions": {"user_seen": "known user_id in the extra 4,484 randomized fit feeds",
                        "item_seen": "any candidate item_id present in those extra feeds, independent of labels"},
        "global_delta_ndcg": float(np.mean(delta)), "results": results, "descriptive_segments": breakdown,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scores", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--metadata", type=Path, default=RAW)
    args = cli.parse_args()
    result = audit(partition(args.metadata), pl.read_parquet(args.scores).sort("feed_id"))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
