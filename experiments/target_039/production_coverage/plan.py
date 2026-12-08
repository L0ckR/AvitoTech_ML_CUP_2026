"""Match continuation budgets while varying how many distinct production feeds recur."""

import argparse
from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl


REPEATS = 4
TIME_BUCKET_SECONDS = 43_200
HISTORY_BIN = 64
SECONDS_PER_DAY = 86_400
RAW = Path("/tmp/avito-ml-cup-2026/neural-raw/train/impressions")
PREPARED = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features/train")
INVENTORY = Path("/tmp/avito-hindsight-expanded-039/inventory.json")
SEEDS = (666, 42)


def read_metadata(paths, *, history_limit=256):
    """Read feed counts and the per-shard row index used by chronological FeedData."""
    if isinstance(paths, Mapping):
        named = {str(name): Path(path) for name, path in paths.items()}
    else:
        pairs = [(Path(path).name, Path(path)) for path in paths]
        named = dict(pairs)
        if len(named) != len(pairs):
            raise ValueError("Production shard basenames must be unique")
    if not named or history_limit <= 0:
        raise ValueError("Need production shards and a positive history limit")
    queries = []
    for name, path in sorted(named.items()):
        source = pl.scan_parquet(path).select(
            "feed_id", "timestamp", pl.lit(name).alias("part"),
            pl.col("item_id").list.len().alias("candidates"),
            pl.col("history__item_id").list.len().clip(upper_bound=history_limit).alias("history_length"),
            pl.col("target").list.sum().alias("positives"),
        )
        queries.append(source.sort("timestamp", "feed_id").with_row_index("feed_index"))
    data = pl.concat(queries).collect()
    if (not len(data) or data["feed_id"].n_unique() != len(data)
            or data.null_count().sum_horizontal().item()
            or not data.select(((pl.col("positives") >= 0)
                                & (pl.col("positives") <= pl.col("candidates"))
                                & (pl.col("candidates") > 0)).all()).item()):
        raise ValueError("Production metadata contains duplicate, missing or invalid feed rows")
    return data


def stable_hash(feed_id, seed):
    """Mix feed identifiers with a seed using platform-independent unsigned arithmetic."""
    mixed = feed_id.astype(np.uint64) ^ np.uint64(seed)
    mixed += np.uint64(0x9E3779B97F4A7C15)
    mixed = (mixed ^ (mixed >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    mixed = (mixed ^ (mixed >> 27)) * np.uint64(0x94D049BB133111EB)
    return mixed ^ (mixed >> 31)


def cells_for(metadata):
    return metadata.with_columns(
        (pl.col("timestamp") // TIME_BUCKET_SECONDS).alias("time_bucket"),
        (pl.col("history_length") // HISTORY_BIN).alias("history_bin"),
    )


def build_plan(metadata, *, seed, exposures=8192, batch_size=64):
    """Return equal-shaped feed-ID schedules plus the original source rows for each quartet.

    Round zero shares identical feeds. The wide arm visits the other three members
    in subsequent rounds. The repeated arm replays its member once in each round.
    """
    if seed < 0 or exposures < 1 or batch_size < 1 or exposures % (REPEATS * batch_size):
        raise ValueError("The exposure budget must contain four equal rounds of full batches")
    roster = cells_for(metadata)
    ordered = roster.with_columns(pl.Series("hash", stable_hash(roster["feed_id"].to_numpy(), seed))).sort(
        "time_bucket", "candidates", "history_bin", "positives", "hash", "feed_id",
    )
    strata = ordered.select("time_bucket", "candidates", "history_bin", "positives").to_numpy()
    breaks = np.r_[0, np.flatnonzero(np.any(strata[1:] != strata[:-1], axis=1)) + 1, len(ordered)]
    groups = [np.arange(start, start + (end - start) // REPEATS * REPEATS)
              for start, end in zip(breaks[:-1], breaks[1:], strict=True) if end - start >= REPEATS]
    if not groups:
        raise ValueError("No matching production feed quartets")
    source = np.concatenate(groups).reshape(-1, REPEATS)
    total = exposures // REPEATS
    if len(source) < total:
        raise ValueError(f"Need {total} eligible quartets, found {len(source)}")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 512, REPEATS]))
    selected = source[rng.choice(len(source), total, replace=False)]
    sample = ordered[selected.ravel()].drop("hash").with_columns(
        pl.Series("quartet", np.repeat(np.arange(total), REPEATS)),
        pl.Series("round", np.tile(np.arange(REPEATS), total)),
    )
    plan_ids = sample["feed_id"].to_numpy().astype(np.int64).reshape(total, REPEATS)
    order = np.stack([rng.permutation(total) for _ in range(REPEATS)])
    wide = plan_ids[order, np.arange(REPEATS)[:, None]].reshape(-1, batch_size)
    repeat = plan_ids[order, 0].reshape(-1, batch_size)
    sample_ids = plan_ids.ravel()
    by_id = np.argsort(sample_ids)
    w_rows, r_rows = (by_id[np.searchsorted(sample_ids[by_id], ids)] for ids in (wide, repeat))
    for key in ("time_bucket", "candidates", "history_bin", "positives"):
        values = sample[key].to_numpy()
        np.testing.assert_array_equal(values[w_rows], values[r_rows])
    np.testing.assert_array_equal(wide[:total // batch_size], repeat[:total // batch_size])
    if (len(np.unique(wide)) != exposures or len(np.unique(repeat)) != total
            or not np.all(np.unique(repeat, return_counts=True)[1] == REPEATS)):
        raise ValueError("Wide and repeated feed multiplicities differ from the planned experiment")

    counts = sample["candidates"].to_numpy()[w_rows]
    positives = sample["positives"].to_numpy()[w_rows]
    coverage = {
        label: {"exposures": int(mask.sum()), "positive_feeds": int(((positives > 0) & mask).sum())}
        for label, mask in {"up_to_50": counts <= 50, "51_to_119": (counts >= 51) & (counts <= 119),
                            "120_plus": counts >= 120}.items()
    }
    audit = {
        "seed": seed, "exposures_per_arm": exposures, "steps_per_arm": len(wide), "batch_size": batch_size,
        "wide_distinct_feeds": exposures, "repeat_distinct_feeds": total, "eligible_distinct_feeds": source.size,
        "candidates_per_arm": int(counts.sum()), "positives_per_arm": int(positives.sum()),
        "positive_feeds_per_arm": int((positives > 0).sum()), "size_coverage": coverage,
        "wide_shards": sample["part"].n_unique(), "repeat_shards": sample.filter(pl.col("round") == 0)["part"].n_unique(),
        "time_buckets": sample["time_bucket"].n_unique(), "history_bins": sample["history_bin"].n_unique(),
        "wide_schedule_sha256": hashlib.sha256(wide.astype("<i8").tobytes()).hexdigest(),
        "repeat_schedule_sha256": hashlib.sha256(repeat.astype("<i8").tobytes()).hexdigest(),
    }
    rows_in_schedule = np.empty((total, REPEATS), dtype=np.int32)
    rows_in_schedule[order, np.arange(REPEATS)[:, None]] = np.arange(exposures).reshape(REPEATS, total)
    sample = sample.with_columns(pl.Series("schedule_index", rows_in_schedule.ravel()))
    return {"wide": wide, "repeat": repeat, "quartets": sample, "audit": audit}


def inventory_summary(data, val_first):
    latest = data["timestamp"].max()
    if latest >= val_first:
        raise ValueError("Production must precede all randomized impressions")
    width = data["candidates"].cast(pl.Int64)
    cells = cells_for(data).group_by("time_bucket", "candidates", "history_bin", "positives").len()
    kept = (cells["len"].cast(pl.Int64) // REPEATS) * REPEATS
    return {
        "shards": data["part"].n_unique(), "feeds": len(data), "candidates": int(width.sum()),
        "positives": int(data["positives"].cast(pl.Int64).sum()),
        "date_min_utc": datetime.fromtimestamp(data["timestamp"].min(), timezone.utc).isoformat(),
        "date_max_utc": datetime.fromtimestamp(latest, timezone.utc).isoformat(),
        "observed_days": data.select((pl.col("timestamp") // SECONDS_PER_DAY).n_unique()).item(),
        "max_candidates": width.max(), "max_history_length": data["history_length"].max(),
        "quartet_eligible_feeds": int(kept.sum()), "quartet_eligible_candidates": int((kept * cells["candidates"]).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--schedule-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--exposures", type=int, default=8192)
    args = parser.parse_args()
    inventory = json.loads(INVENTORY.read_text())
    if len(inventory) != 62:
        raise ValueError("Expected the 62 verified official local shard entries")
    raw = {path.name: path for path in RAW.glob("*.parquet") if (PREPARED / path.name).is_file()}
    if len(raw) != 16 or not raw.keys() <= inventory.keys():
        raise ValueError("The sixteen local raw/feature shards must all have verified official counterparts")
    complete = read_metadata({name: record["path"] for name, record in inventory.items()})
    prepared = read_metadata(raw)
    columns = ["feed_id", "timestamp", "part", "feed_index", "candidates", "history_length", "positives"]
    if not prepared.select(columns).equals(complete.filter(pl.col("part").is_in(list(raw))).select(columns)):
        raise ValueError("Raw/feature shard metadata differs from named official files")
    val = pl.scan_parquet(sorted(Path("/tmp/avito-model-plan/real_val/impressions").glob("*.parquet")))
    first = val.select(pl.col("timestamp").min()).collect().item()
    args.schedule_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "inventory_sha256": hashlib.sha256(INVENTORY.read_bytes()).hexdigest(),
        "time_bucket_seconds": TIME_BUCKET_SECONDS, "history_bin_width": HISTORY_BIN,
        "repeats": REPEATS, "first_randomized_timestamp": first,
        "verified_local": inventory_summary(complete, first), "prepared_overlap": inventory_summary(prepared, first),
        "plans": [],
    }
    for seed in SEEDS:
        plan = build_plan(prepared, seed=seed, exposures=args.exposures, batch_size=args.batch_size)
        case = args.schedule_dir / f"seed-{seed}.parquet"
        plan["quartets"].sort("schedule_index").write_parquet(case)
        report["plans"].append({**plan["audit"], "schedule_sha256": hashlib.sha256(case.read_bytes()).hexdigest()})
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
