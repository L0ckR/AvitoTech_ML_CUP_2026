"""Quantify position coupling and make matched samples of production slates."""

from collections import defaultdict

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import ordinal

PRODUCTION_CUTOFF = 1789603200  # 17 September 2026 UTC
SEED = 20261119
COUNT = 8192
WIDTH_MIN = 24
WEAK_MAX = 1.50
STRONG_MIN = 2.70
KEYS = ("feed_id", "item_id")
RANK_COLUMNS = [f"f{i}_feed_rank" for i in range(1, 6)]
ARMS = ("weak", "strong", "mixed")


def group_arrays(frame):
    feed = frame["feed_id"].to_numpy()
    ids, starts, sizes = np.unique(feed, return_index=True, return_counts=True)
    return feed, ids, starts, sizes, np.repeat(np.arange(len(ids)), sizes)


def max_association(ranks, positions, starts, sizes, group):
    centered_rank = ranks - (np.add.reduceat(ranks, starts, axis=0) / sizes[:, None])[group]
    centered_pos = positions - (np.add.reduceat(positions, starts) / sizes)[group]
    dot = np.add.reduceat(centered_rank * centered_pos[:, None], starts, axis=0)
    variance = np.add.reduceat(centered_rank**2, starts, axis=0)
    normalizer = np.sqrt(variance * np.add.reduceat(centered_pos**2, starts)[:, None])
    correlation = np.divide(dot, normalizer, out=np.zeros_like(dot), where=normalizer > 0)
    return np.abs(correlation).max(axis=1) * np.sqrt(sizes - 1), (variance > 1e-10).sum(axis=1)


def production_summaries(paths, raw=False):
    summaries = []
    rng = np.random.default_rng(SEED)
    fields = [*KEYS, "timestamp", "user_id", "pos", "target", "category_id", "feed_category_count", *RANK_COLUMNS]
    for part in paths:
        source = pl.scan_parquet(part)
        if raw:
            values = (*KEYS[1:], "pos", "target", "category_id", *(f"f{i}" for i in range(1, 6)))
            source = (source.filter(pl.col("item_id").list.len() >= WIDTH_MIN)
                      .select("feed_id", "timestamp", "user_id", *values).explode(*values)
                      .with_columns(pl.len().over("feed_id", "category_id").alias("feed_category_count"),
                                    *(pl.col(f"f{i}").rank("average").over("feed_id").alias(f"f{i}_feed_rank")
                                      for i in range(1, 6))))
        else:
            source = source.filter(pl.col("feed_size") >= WIDTH_MIN)
        frame = (source.select(fields).sort(*KEYS).collect()
                 .with_columns(pl.col("pos").rank().over("feed_id").alias("position_rank")))
        feed, ids, starts, sizes, groups = group_arrays(frame)
        ranks = frame.select(RANK_COLUMNS).fill_nan(0.5).fill_null(0.5).to_numpy().astype(np.float64)
        observed, dimensions = max_association(ranks, frame["position_rank"].to_numpy(), starts, sizes, groups)
        shuffled_position = ordinal(feed, frame["item_id"].to_numpy(), rng.random(len(frame)))
        shuffled, _ = max_association(ranks, shuffled_position, starts, sizes, groups)
        pos, target = frame["pos"].to_numpy(), frame["target"].to_numpy()
        count = np.add.reduceat(target.astype(np.int32), starts)
        max_pos = np.maximum.reduceat(pos, starts)
        maximal_candidate_share = np.maximum.reduceat(frame["feed_category_count"].to_numpy(), starts) / sizes
        last_positive = np.maximum.reduceat(np.where(target > 0, pos, -1), starts)
        first_positive = np.minimum.reduceat(np.where(target > 0, pos, 32767), starts)
        if (count <= 0).any() or (pos < 0).any():
            raise ValueError("Unexpected target or position in production")
        summaries.append(pl.DataFrame({
            "feed_id": ids, "timestamp": frame["timestamp"].to_numpy()[starts],
            "user_id": frame["user_id"].to_numpy()[starts], "width": sizes,
            "positives": count, "first_positive": first_positive, "max_pos": max_pos,
            "terminal": last_positive == max_pos - np.where(max_pos < 30, 2, 0),
            "category_share": maximal_candidate_share, "dimensions": dimensions,
            "observed": observed, "placebo": shuffled,
        }))
    return pl.concat(summaries).sort("feed_id")


def select_feeds(summary, excluded, cap=COUNT):
    early = summary.filter((pl.col("timestamp") < PRODUCTION_CUTOFF) & ~pl.col("user_id").is_in(excluded))
    late = summary.filter((pl.col("timestamp") >= PRODUCTION_CUTOFF) & ~pl.col("user_id").is_in(excluded))
    pre_pivot = late.filter(pl.col("user_id") > 0)["user_id"].unique().implode()
    early = early.filter(~pl.col("user_id").is_in(pre_pivot))
    if not len(early) or not len(late):
        raise ValueError("No candidates in a production period")
    strata = early.select(
        (pl.col("timestamp") // 86400).alias("day"), "width", "positives", "terminal", "dimensions",
        (pl.col("max_pos") < 30).alias("short_positions"),
        (pl.col("category_share") * 4).floor().clip(0, 3).cast(pl.Int8).alias("dominance"),
    ).rows()
    first = np.searchsorted([2, 9, 29, 79], early["first_positive"].to_numpy())
    z = early["observed"].to_numpy()
    buckets = defaultdict(lambda: ([], []))
    for j, (key, position_bin) in enumerate(zip(strata, first, strict=True)):
        if z[j] <= WEAK_MAX:
            buckets[(*key, position_bin)][0].append(j)
        elif z[j] >= STRONG_MIN:
            buckets[(*key, position_bin)][1].append(j)
    rng = np.random.default_rng(SEED)
    pairs = [np.column_stack((rng.permutation(low)[:n], rng.permutation(high)[:n]))
             for low, high in buckets.values() if (n := min(len(low), len(high))) > 0]
    paired = np.concatenate(pairs)
    size = min(cap, 32 * (len(paired) // 32))
    if size < 4096:
        raise ValueError(f"Too few paired production slates ({size})")
    chosen = paired[rng.choice(len(paired), size=size, replace=False)]
    mix = rng.permutation(np.repeat((0, 1), size // 2))
    ids = early["feed_id"].to_numpy()
    indices = (chosen[:, 0], chosen[:, 1], chosen[np.arange(size), mix])
    selected = {name: ids[ix] for name, ix in zip(ARMS, indices, strict=True)}
    held = late[rng.choice(len(late), size=min(8192, len(late)), replace=False)]
    stats = {
        "pair_pool": len(paired), "chosen_pairs": size,
        "arms": {arm: {"feeds": len(ix), "candidates": int(early["width"].to_numpy()[ix].sum()),
                       "positives": int(early["positives"].to_numpy()[ix].sum()),
                       "observed_median": float(np.median(z[ix]))}
                 for arm, ix in zip(ARMS, indices, strict=True)},
        "late_production": {"available_feeds": len(late), "held_feeds": len(held),
                            "observed_weak_share": float((late["observed"] <= WEAK_MAX).mean()),
                            "shuffled_weak_share": float((late["placebo"] <= WEAK_MAX).mean()),
                            "observed_strong_share": float((late["observed"] >= STRONG_MIN).mean()),
                            "shuffled_strong_share": float((late["placebo"] >= STRONG_MIN).mean())},
    }
    return selected, held, stats
