"""Extend the original pairs with disjoint matched controls from the new shards."""
import json
from pathlib import Path

import polars as pl

from experiments.target_039.position_permutation.refit import match as original


HERE = Path(__file__).resolve().parent
COLUMNS = ["feed_id", "size", "positives", "timestamp", "user_id", "shard"]


def check_pairs(pairs, roster):
    frames = []
    for prefix, selected in (("selected", True), ("control", False)):
        rows = pairs.select(pl.col(f"{prefix}_{c}").alias(c) for c in COLUMNS)
        expected = roster.filter(pl.col("central80") == selected).select(COLUMNS)
        if not selected:
            expected = expected.join(rows.select("feed_id"), on="feed_id", how="semi")
        if not rows.sort("feed_id").equals(expected.sort("feed_id").cast(rows.schema)):
            raise ValueError(f"{prefix} pairs differ from the position and outcome roster")
        frames.append(rows["feed_id"])
    if pl.concat(frames).n_unique() != 2 * len(pairs):
        raise ValueError("Selected and control IDs must be distinct")


def summarize(pairs):
    sizes = pairs["selected_size"].cast(pl.Int64) - pairs["control_size"].cast(pl.Int64)
    positives = pairs["selected_positives"].cast(pl.Int64) - pairs["control_positives"].cast(pl.Int64)
    return {
        "pairs": len(pairs),
        "exact_size_and_positives": int(((sizes == 0) & (positives == 0)).sum()),
        "same_positives": int((positives == 0).sum()),
        "mean_absolute_size_difference": float(sizes.abs().mean()),
        "absolute_positive_difference_sum": int(positives.abs().sum()),
        "selected_candidates": int(pairs["selected_size"].sum()),
        "control_candidates": int(pairs["control_size"].sum()),
        "selected_positives": int(pairs["selected_positives"].sum()),
        "control_positives": int(pairs["control_positives"].sum()),
    }


def main():
    roster_path = HERE / "roster.parquet"
    roster = pl.read_parquet(roster_path)
    if (roster["feed_id"].n_unique() != len(roster) or roster["size"].min() < 120
            or roster["positives"].min() < 1 or roster.select(pl.any_horizontal(pl.all().is_null()).any()).item()):
        raise ValueError("Invalid expansion roster")
    old = roster.filter(~pl.col("added_shard"))
    new = roster.filter(pl.col("added_shard")).sort("feed_id")
    if (old["shard"].n_unique(), new["shard"].n_unique(), len(old)) != (64, 64, 74503):
        raise ValueError("Expected two disjoint sets of 64 complete shards")
    if set(old["shard"]) & set(new["shard"]):
        raise ValueError("Repeated shard in expansion")
    original_path = original.HERE / "pairs.parquet"
    pinned = json.loads((original.HERE / "matching.json").read_text())["pairs_sha256"]
    if original.digest(original_path) != pinned:
        raise ValueError("Original training pairs changed")
    old_pairs = pl.read_parquet(original_path)
    check_pairs(old_pairs, old)
    new_pairs, exact, same_pos = original.build_pairs(new.rename({"central80": "conservative"}))
    check_pairs(new_pairs, new)
    additions = summarize(new_pairs)
    if (additions["exact_size_and_positives"], additions["same_positives"]) != (exact, same_pos):
        raise ValueError("Mismatch between match stages and resulting pairs")
    pairs = pl.concat([old_pairs, new_pairs.cast(old_pairs.schema)]).sort("selected_feed_id")
    check_pairs(pairs, roster)
    target = HERE / "pairs.parquet"
    stage = target.with_suffix(".partial")
    pairs.write_parquet(stage, compression="zstd")
    stage.replace(target)
    report = {
        "n_pairs": len(pairs), "unselected_new_pool": int((~new["central80"]).sum()),
        "existing": summarize(old_pairs), "additional": additions, "combined": summarize(pairs),
        "random_seed": original.SEED, "original_pairs_sha256": pinned,
        "roster_sha256": original.digest(roster_path), "pairs_sha256": original.digest(target),
    }
    target = HERE / "matching.json"
    stage = target.with_suffix(".partial")
    stage.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    stage.replace(target)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
