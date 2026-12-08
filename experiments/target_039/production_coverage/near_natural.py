"""Measure the attainable width distribution of exact feed quartets at larger budgets."""

import argparse
from collections import namedtuple
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.target_039.production_coverage.plan import INVENTORY, read_metadata, stable_hash


REPEATS = 4
DAY = 86_400
MOSCOW = 3 * 3_600
SEED = 666
BUDGETS = (65_536, 131_072, 262_144)
VAL = Path("/tmp/avito-model-plan/real_val/impressions")
Recipe = namedtuple("Recipe", "shard_block time_bucket history_bin max_time_span")
RECIPES = (
    Recipe(62, DAY // 2, 64, DAY // 2),
    Recipe(62, DAY, 64, DAY),
    Recipe(62, DAY, 128, DAY),
    Recipe(62, 0, 64, DAY),
    Recipe(62, 0, 128, DAY // 2),
    Recipe(16, 0, 64, DAY),
    Recipe(16, 0, 128, DAY),
    Recipe(8, 0, 64, DAY),
    Recipe(8, 0, 128, DAY),
    Recipe(8, 0, 256, DAY),
)


def read_source():
    inventory = json.loads(INVENTORY.read_text())
    if len(inventory) != 62:
        raise ValueError("Need all 62 verified local official production shards")
    files = {part: entry["path"] for part, entry in sorted(inventory.items())}
    source = read_metadata(files)
    val_first = pl.scan_parquet(sorted(VAL.glob("*.parquet"))).select(pl.col("timestamp").min()).collect().item()
    if source["timestamp"].max() >= val_first:
        raise ValueError("Production must chronologically precede all randomized impressions")
    categories = pl.concat([
        pl.scan_parquet(path).select(
            "feed_id",
            pl.col("category_id").list.eval(pl.element().mode()).list.min().alias("primary_category"),
        )
        for path in files.values()
    ]).collect()
    source = (
        source.join(categories, on="feed_id", how="left", validate="1:1")
        .sort("part", "feed_index")
        .with_columns((pl.col("part").rank("dense") - 1).cast(pl.Int64).alias("part_index"))
    )
    if source["primary_category"].null_count():
        raise ValueError("Every production feed needs a dominant category")
    return source, val_first


def make_quartets(widths, positives, histories, timestamps, shards, feed_ids, recipe):
    history_bin = histories // recipe.history_bin
    shard_block = shards // recipe.shard_block
    time_bucket = ((timestamps + MOSCOW) // recipe.time_bucket if recipe.time_bucket
                   else np.zeros_like(timestamps))
    order = np.lexsort((stable_hash(feed_ids, SEED), timestamps, history_bin, positives,
                        widths, time_bucket, shard_block))
    labels = np.stack((shard_block, time_bucket, widths, positives, history_bin), axis=-1)[order]
    breaks = np.r_[0, np.flatnonzero(np.any(labels[1:] != labels[:-1], axis=1)) + 1, len(labels)]
    rng = np.random.default_rng(SEED)
    selected = []
    for start, end in zip(breaks[:-1], breaks[1:], strict=True):
        usable = (end - start) // REPEATS * REPEATS
        if usable:
            discard_first = rng.integers(end - start - usable + 1)
            selected.append(order[start + discard_first:start + discard_first + usable])
    quartets = np.concatenate(selected).reshape(-1, REPEATS)
    return quartets[np.ptp(timestamps[quartets], axis=1) <= recipe.max_time_span]


def quota_labels(quartets, widths, timestamps, scheme):
    if scheme == "width":
        return widths, widths[quartets[:, 0]]
    width_bin = (widths - 1) // 25
    if scheme == "width25":
        return width_bin, width_bin[quartets[:, 0]]
    if scheme == "width25_day":
        day = (timestamps + MOSCOW) // DAY
        quartet_day = (np.median(timestamps[quartets], axis=1).astype(np.int64) + MOSCOW) // DAY
        buckets = width_bin.max() + 1
        return width_bin + buckets * (day - day.min()), width_bin[quartets[:, 0]] + buckets * (quartet_day - day.min())
    raise ValueError(f"Unknown quota scheme: {scheme}")


def quota_sample(quartets, widths, timestamps, budget, scheme):
    """Allocate integer quotas by largest remainder and draw deterministic reserve quartets."""
    source_labels, eligible_labels = quota_labels(quartets, widths, timestamps, scheme)
    total = budget // REPEATS
    ideal = np.bincount(source_labels) * (total / len(widths))
    quota = ideal.astype(np.int64)
    remaining = total - quota.sum()
    quota[np.lexsort((np.arange(len(quota)), quota - ideal))[:remaining]] += 1
    shortage = np.maximum(quota - np.bincount(eligible_labels, minlength=len(quota)), 0).sum()

    order = np.argsort(eligible_labels, kind="stable")
    labels = eligible_labels[order]
    breaks = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
    rng = np.random.default_rng(SEED)
    used, reserve = [], []
    for start, end in zip(breaks[:-1], breaks[1:], strict=True):
        choices = rng.permutation(order[start:end])
        count = min(len(choices), quota[labels[start]])
        used.append(choices[:count])
        reserve.append(choices[count:])
    selected = np.concatenate(used)
    if shortage:
        selected = np.r_[selected, rng.choice(np.concatenate(reserve), shortage, replace=False)]
    if len(selected) != total or len(np.unique(selected)) != total:
        raise ValueError("Quota sampling must fill the budget with distinct quartets")
    return quartets[selected], int(shortage)


def total_variation(full, subset):
    size = max(full.max(), subset.max()) + 1
    first, second = (np.bincount(values, minlength=size) for values in (full, subset))
    return float(0.5 * np.abs(first / first.sum() - second / second.sum()).sum())


def compare(quartets, replacements, widths, positives, histories, timestamps, categories, shards, days, size_band):
    if (not np.all(widths[quartets] == widths[quartets[:, :1]])
            or not np.all(positives[quartets] == positives[quartets[:, :1]])):
        raise ValueError("Every matched quartet must have exact candidate widths and positive counts")
    rng = np.random.default_rng(97)
    wide = quartets.ravel()
    anchors = quartets[np.arange(len(quartets)), rng.integers(REPEATS, size=len(quartets))]
    if len(np.unique(wide)) != len(wide):
        raise ValueError("Sampled quartets shared a feed")
    time_gap = np.abs(timestamps[quartets] - timestamps[anchors, None]) / 3_600
    history_gap = np.abs(histories[quartets] - histories[anchors, None])
    return {
        "reserve_fraction": replacements / len(quartets),
        "wide_average_candidates": float(widths[wide].mean()),
        "wide_exact_width_tvd": total_variation(widths, widths[wide]),
        "wide_width10_tvd": total_variation((widths - 1) // 10, (widths[wide] - 1) // 10),
        "wide_size3_tvd": total_variation(size_band, size_band[wide]),
        "wide_primary_category_tvd": total_variation(categories, categories[wide]),
        "wide_history64_tvd": total_variation(histories // 64, histories[wide] // 64),
        "wide_moscow_day_tvd": total_variation(days, days[wide]),
        "paired_primary_category_tvd": total_variation(categories[wide], categories[anchors]),
        "paired_history64_tvd": total_variation(histories[wide] // 64, histories[anchors] // 64),
        "paired_moscow_day_tvd": total_variation(days[wide], days[anchors]),
        "paired_time_hours_mean": float(time_gap.mean()),
        "paired_time_hours_p95": float(np.quantile(time_gap, 0.95)),
        "paired_abs_history_length_mean": float(history_gap.mean()),
        "paired_abs_history_length_p95": float(np.quantile(history_gap, 0.95)),
        "shards": int(len(np.unique(shards[wide]))),
    }


def run():
    source, val_first = read_source()
    columns = ("candidates", "positives", "history_length", "timestamp", "primary_category", "part_index", "feed_id")
    widths, positives, histories, times, categories, shards, ids = (
        source[column].to_numpy().astype(np.int64) for column in columns
    )
    days = (times + MOSCOW) // DAY
    days -= days.min()
    bands = np.select([widths <= 50, widths <= 119], [0, 1], default=2)
    results = []
    for recipe in RECIPES:
        eligible = make_quartets(widths, positives, histories, times, shards, ids, recipe)
        for budget, scheme in product(BUDGETS, ("width", "width25", "width25_day")):
            if eligible.size >= budget:
                picked, replacements = quota_sample(eligible, widths, times, budget, scheme)
                row = compare(picked, replacements, widths, positives, histories, times, categories, shards, days, bands)
                results.append({**recipe._asdict(), "budget": budget, "quota": scheme,
                                "eligible_exposures": int(eligible.size), **row})
    return {
        "inventory_sha256": hashlib.sha256(INVENTORY.read_bytes()).hexdigest(), "seed": SEED,
        "production_feeds": len(source), "production_candidates": int(widths.sum()),
        "production_timestamp_max": int(times.max()), "first_randomized_timestamp": val_first,
        "source_average_candidates": float(widths.mean()), "source_size3_counts": np.bincount(bands).tolist(),
        "recipes": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n")
