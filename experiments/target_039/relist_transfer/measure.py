"""Measure chronology-safe transfer across highly similar past listings."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "retrieval"))
from measure import FIT_END, R02, TRAIN, TUNE_END, VAL, load_vectors, paired_statistics
from quantize import unit

ARCHIVE = Path("/tmp/avito-fulltrain/target-039-results")
PRIOR = ARCHIVE / "returning-039/prior-feeds.parquet"
ITEM_PRIOR = ARCHIVE / "full-item-039-bundle/item-aggregates.parquet"
KEYS = ("feed_id", "item_id")
IDX = "item_id__embedding_idx"
ATTRS = ("item_id", "category_id", IDX, "target")
THRESHOLDS = (0.995, 0.99, 0.98)


def read_events(path):
    previous = pl.read_parquet(path, columns=["user_id", "timestamp", *ATTRS])
    if previous["user_id"].min() <= 0:
        raise ValueError("Previous feeds must have a known user")
    profiles = defaultdict(list)
    for user, *values in previous.select("user_id", *ATTRS).iter_rows():
        profiles[user].append(np.asarray(values, dtype=np.int32).T)
    return profiles, previous["timestamp"].max()


def normalized(indices, vectors):
    out = np.zeros((len(indices), vectors.shape[1]), dtype=np.float32)
    valid = indices >= 0
    out[valid] = unit(vectors[indices[valid]])
    return out


def compare_to_past(items, categories, indices, previous, source, destination):
    size = len(items)
    if previous is None:
        return np.zeros((size, 2), dtype=bool), np.zeros((size, 2), dtype=np.float32)
    old_items, old_categories, old_indices, labels = np.unique(
        np.concatenate(previous), axis=0
    ).T
    identical = items[:, None] == old_items[None, :]
    old_positive = labels != 0
    exact = np.column_stack((identical.any(1), (identical & old_positive).any(1)))

    closest = normalized(indices, destination) @ normalized(old_indices, source).T
    closest *= (~identical) & (categories[:, None] == old_categories[None, :])
    near = np.column_stack((closest.max(1), (closest * old_positive).max(1)))
    return exact, near


def features(path):
    rows = (
        pl.scan_parquet(sorted((VAL / "impressions").glob("*.parquet")))
        .filter(pl.col("timestamp") > FIT_END)
        .select("feed_id", "user_id", "timestamp", *ATTRS)
        .sort("feed_id")
        .collect()
    )
    profiles, last_prior = read_events(path)
    if rows["timestamp"].min() <= last_prior:
        raise ValueError("Prior observations must strictly precede evaluation")
    source = load_vectors(TRAIN)
    destination = load_vectors(VAL)
    flags, similarities = [], []
    for user, items, categories, indices in rows.select("user_id", *ATTRS[:-1]).iter_rows():
        exact, near = compare_to_past(
            np.asarray(items, dtype=np.int32),
            np.asarray(categories, dtype=np.int8),
            np.asarray(indices, dtype=np.int32),
            profiles.get(user),
            source,
            destination,
        )
        flags.append(exact)
        similarities.append(near)
    exact, exact_positive = np.concatenate(flags).T
    near, near_positive = np.concatenate(similarities).T
    result = (
        rows.drop(IDX)
        .with_columns(pl.col("item_id").list.len().alias("size"))
        .explode("item_id", "category_id", "target")
        .with_columns(
            pl.Series("exact", exact),
            pl.Series("exact_positive", exact_positive),
            pl.Series("near", near),
            pl.Series("near_positive", near_positive),
        )
        .sort(KEYS)
    )
    return result, last_prior


def controls(rows):
    popularity = pl.read_parquet(ITEM_PRIOR, columns=["item_id", "views"])
    closest = rows.join(popularity, on="item_id", how="left", validate="m:1").sort(KEYS)
    outer = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(KEYS)
    if not closest.select(*KEYS, "target").equals(outer.select(*KEYS, "target")):
        raise ValueError("Evaluation candidate keys or labels changed")
    return closest.with_columns(
        pl.Series("score", outer["score"]),
        (1 + pl.col("views").fill_null(0)).log(2).floor().cast(pl.Int8).alias("popular"),
    )


def rarity(flag, feeds, y):
    count = int(flag.sum())
    positive = int(y[flag].sum())
    return {
        "candidates": count,
        "feeds": int(np.unique(feeds[flag]).size),
        "positives": positive,
        "candidate_fraction": count / len(y),
        "positive_fraction": positive / int(y.sum()),
        "target_rate": positive / count if count else None,
    }


def gains(y, score, flag):
    """Largest available gain if only marked rows can change relative order."""
    ranking = np.argsort(-score, kind="stable")
    sorted_y = y[ranking]
    sorted_flag = flag[ranking]
    hits = int(y.sum())
    if not hits:
        return 0.0, 0.0, 0.0
    discounts = 1 / np.log2(2 + np.arange(len(y)))
    ideal = discounts[:hits].sum()
    first = int(sorted_y[sorted_flag].sum())
    ordered = np.concatenate(
        [np.ones(first), sorted_y[~sorted_flag], np.zeros(sorted_flag.sum() - first)]
    )
    baseline = (discounts * sorted_y).sum() / ideal
    additive = (discounts * ordered).sum() / ideal - baseline
    top_boost = (discounts * y[np.r_[ranking[sorted_flag], ranking[~sorted_flag]]]).sum() / ideal
    return additive, (1 - baseline) if flag.any() else 0.0, top_boost - baseline


def evaluate(rows, threshold, positive_only):
    (feed, user, target, score, exact, near, near_positive, popular, category) = (
        rows[key].to_numpy()
        for key in (
            "feed_id", "user_id", "target", "score", "exact", "near",
            "near_positive", "popular", "category_id",
        )
    )
    cosine = near_positive if positive_only else near
    flag = (cosine >= threshold) & ~exact
    _, starts, sizes = np.unique(feed, return_index=True, return_counts=True)
    verified = np.flatnonzero(np.add.reduceat(flag.view(np.uint8), starts))
    reorder = np.zeros((len(starts), 3), dtype=np.float64)
    placebo, treated, users, gaps = [], [], [], []
    for group in verified:
        start, size = starts[group], sizes[group]
        sl = slice(start, start + size)
        active = flag[sl]
        reorder[group] = gains(target[sl], score[sl], active)
        inactive = ~active & ~exact[sl] & (near[sl] < threshold)
        cat = category[sl]
        bin_ = popular[sl]
        reference = score[sl]
        available = np.flatnonzero(inactive)
        for index in np.flatnonzero(active):
            allowed = available[(cat[available] == cat[index]) & (bin_[available] == bin_[index])]
            if not len(allowed):
                continue
            paired = allowed[np.abs(reference[allowed] - reference[index]).argmin()]
            placebo.append(target[start + paired])
            treated.append(target[start + index])
            cluster = user[start] if user[start] > 0 else -int(feed[start]) - 1
            users.append(cluster)
            gaps.append(abs(reference[paired] - reference[index]) / size)
    matched = None
    if placebo:
        interval = paired_statistics(np.asarray(treated) - placebo, np.asarray(users))
        matched = {
            "pairs": len(placebo),
            "treated_rate": float(np.mean(treated)),
            "placebo_rate": float(np.mean(placebo)),
            "delta_target_rate": interval["delta_ndcg"],
            "ci95_paired_user": interval["ci95"],
            "p_signflip_two_sided": interval["p_signflip_two_sided"],
            "mean_abs_r02_rank_fraction_gap": float(np.mean(gaps)),
        }
    return {
        "coverage": rarity(flag, feed, target),
        "oracle_move_marked_ndcg_gain": float(reorder[:, 0].mean()),
        "oracle_rerank_all_affected_feeds_gain": float(reorder[:, 1].mean()),
        "promote_all_marked_ndcg_gain": float(reorder[:, 2].mean()),
        "matched_placebo": matched,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, default=PRIOR)
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    options = parser.parse_args()
    table, last_prior = features(options.prior)
    table = controls(table)
    results = {"max_prior_timestamp": last_prior, "cuts": {}}
    for name, rows in (
        ("early", table.filter(pl.col("timestamp") <= TUNE_END)),
        ("late", table.filter(pl.col("timestamp") > TUNE_END)),
    ):
        feed, y = (rows[k].to_numpy() for k in ("feed_id", "target"))
        results["cuts"][name] = {
            "min_eval_timestamp": rows["timestamp"].min(),
            "feeds": int(np.unique(feed).size),
            "candidates": len(feed),
            "positives": int(y.sum()),
            **{field: rarity(rows[field].to_numpy(), feed, y) for field in ("exact", "exact_positive")},
            **{
                f"{source}_{threshold}": evaluate(rows, threshold, positive_only)
                for source, positive_only in (("past_exposed", False), ("past_positive", True))
                for threshold in THRESHOLDS
            },
        }
    options.output.write_text(json.dumps(results, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
