"""Compare unseen train positions to uniform permutations of each feed's own items."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import polars as pl


HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-position-permutation")
SCORE_DIR = WORK / "scores"
PART_DIR = WORK / "measureparts"
N_NULL = 199
SEED = 2026112001
BANDS = ["<24", "24-50", "51-119", "120+"]
MIN_POWER = .8


def rank_pit(reference, statistic, rng):
    """Randomized exchangeable rank among B+1; the uniform also resolves score ties."""
    less = (reference < statistic[:, None]).sum(axis=1)
    tied = (reference == statistic[:, None]).sum(axis=1)
    return (less + rng.random(len(less)) * (tied + 1)) / (N_NULL + 1)


def central(pit):
    return (pit >= .1) & (pit < .9)


def mixed_order(ranks, fraction, rng):
    """Uniform initial order; re-order only the selected slots by decreasing model score."""
    draws = rng.permuted(ranks, axis=1)
    feeds, n = ranks.shape
    k = min(n, max(2, int(np.rint(n * fraction))))
    positions = np.broadcast_to(np.arange(n, dtype=np.int32), (feeds, n))
    slots = np.sort(rng.permuted(positions, axis=1)[:, :k], axis=1)
    ordered = np.sort(np.take_along_axis(draws, slots, axis=1), axis=1)[:, ::-1]
    np.put_along_axis(draws, slots, ordered, axis=1)
    return draws


def measure_batch(doubled_ranks, rng):
    # Average 1-based score ranks encode exact midranks even when the teacher ties.
    m, n = doubled_ranks.shape
    x = doubled_ranks.astype(np.int32) - (n + 1)
    if np.any(x.sum(axis=1) != 0) or np.any(np.abs(x) >= n):
        raise ValueError("Invalid doubled ranks")
    order = n - 1 - 2 * np.arange(n, dtype=np.int32)
    dot = lambda rows: np.einsum("ij,j->i", rows, order, dtype=np.int64)
    observed = dot(x)
    # Permutations apply to each feed and draw independently along the last axis.
    slots = np.broadcast_to(order, (m, N_NULL, n))
    simulated = rng.permuted(slots, axis=2)
    reference = np.einsum("ijk,ik->ij", simulated, x, dtype=np.int64)
    placebo = dot(rng.permuted(x, axis=1))
    observed_pit = rank_pit(reference, observed, rng)
    placebo_pit = rank_pit(reference, placebo, rng)
    informative = np.any(x != 0, axis=1) & (n > 1)
    x_norm = np.sqrt(np.einsum("ij,ij->i", x, x, dtype=np.int64))
    scale = x_norm * np.linalg.norm(order)
    strength = np.divide(observed, scale, where=informative, out=np.zeros(m))
    wins = ((reference < observed[:, None]).sum(axis=1) + .5 * (reference == observed[:, None]).sum(axis=1)) / N_NULL
    values = {
        "informative": informative, "rho": strength.astype(np.float32), "paired_win": wins.astype(np.float32),
        "single_win": ((observed > placebo) + .5 * (observed == placebo)).astype(np.float32),
        "observed_pit": observed_pit.astype(np.float32), "central80": informative & central(observed_pit),
        "strong95": informative & (observed_pit >= .95), "random_central80": informative & central(placebo_pit),
        "random_strong95": informative & (placebo_pit >= .95),
        "random_win": ((reference < placebo[:, None]).sum(axis=1) + .5 * (reference == placebo[:, None]).sum(axis=1)).astype(np.float32) / N_NULL,
    }
    for fraction, label in ((.25, "mix25_central80"), (.5, "mix50_central80")):
        injected = dot(mixed_order(x, fraction, rng))
        values[label] = informative & central(rank_pit(reference, injected, rng))
    return values


def measure_part(path, output_dir=PART_DIR):
    path = Path(path)
    output = output_dir / path.name
    shard = int(re.fullmatch(r"part-(\d+)\.parquet", path.name)[1])
    source = pl.read_parquet(path).with_columns(pl.col("rank2").list.len().alias("size")).sort("size", "feed_id")
    if source["feed_id"].n_unique() != len(source) or source.null_count().to_numpy().any():
        raise ValueError("Invalid input rows")
    sizes, starts, counts = np.unique(source["size"], return_index=True, return_counts=True)
    parts = []
    for n, start, count in zip(sizes, starts, counts, strict=True):
        n = int(n)
        rng = np.random.default_rng(np.random.SeedSequence([SEED, shard, n]))
        max_rows = max(1, 1_000_000 // (N_NULL * n))
        for i in range(0, count, max_rows):
            batch = source.slice(int(start + i), min(max_rows, int(count - i)))
            ranks = batch["rank2"].explode().to_numpy().reshape(batch.height, n)
            result = measure_batch(ranks, rng)
            parts.append(batch.drop("rank2").hstack(pl.DataFrame(result)))
    metrics = pl.concat(parts).with_columns(
        pl.when(pl.col("size") < 24).then(pl.lit(BANDS[0]))
        .when(pl.col("size") <= 50).then(pl.lit(BANDS[1]))
        .when(pl.col("size") <= 119).then(pl.lit(BANDS[2]))
        .otherwise(pl.lit(BANDS[3])).alias("length_band"))
    output_dir.mkdir(exist_ok=True, parents=True)
    stage = output.with_suffix(".partial")
    metrics.write_parquet(stage)
    stage.replace(output)
    return path.name, len(metrics)


def summarize(frame):
    measured = frame.filter(pl.col("informative"))
    result = {"feeds": len(frame), "candidates": int(frame["size"].sum()), "informative_feeds": len(measured)}
    if measured.is_empty():
        return result
    for col in ("rho", "paired_win", "single_win", "random_win"):
        result[col] = float(measured[col].cast(pl.Float64).mean())
    for name in ("central80", "strong95", "random_central80", "random_strong95", "mix25_central80", "mix50_central80"):
        result[name] = int(measured[name].sum())
        result[name + "_fraction"] = result[name] / len(measured)
    result["mixed_25_rejection"] = 1 - result["mix25_central80_fraction"]
    result["mixed_50_rejection"] = 1 - result["mix50_central80_fraction"]
    result["selected_candidates"] = int(measured.filter(pl.col("central80"))["size"].sum())
    return result


def publish():
    expected = [f"part-{i:03d}.parquet" for i in range(64)]
    if sorted(i.name for i in PART_DIR.glob("part-*.parquet")) != expected:
        raise ValueError("Final report requires all 64 held-out shards")
    frame = pl.read_parquet([PART_DIR / name for name in expected]).sort("feed_id")
    if frame["feed_id"].n_unique() != frame.height:
        raise ValueError("Duplicate feed across score shards")
    by_size = {band: summarize(frame.filter(pl.col("length_band") == band)) for band in BANDS}
    eligible = [band for band, result in by_size.items() if result.get("mixed_25_rejection", 0.) >= MIN_POWER]
    frame = frame.with_columns((pl.col("central80") & pl.col("length_band").is_in(eligible)).alias("conservative"))
    selected = frame.filter(pl.col("conservative"))
    path = HERE / "per_feed.parquet"
    stage = path.with_suffix(".partial")
    frame.write_parquet(stage)
    stage.replace(path)
    report = {
        "reference_permutations_per_feed": N_NULL, "seed": SEED, "statistic": "Spearman(score, -position)",
        "thresholds": {"central": [.1,.9], "strong_upper_percentile": .95, "min_power_25pct": MIN_POWER},
        "all": summarize(frame), "by_size": by_size, "eligible_length_bands": eligible,
        "conservative_feeds": len(selected), "conservative_candidates": int(selected["size"].sum()),
        "per_feed_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    out = HERE / "results.json"
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, count in pool.map(measure_part, args.paths):
            print(name, count, flush=True)
    if args.publish:
        publish()
