"""Size and recency controls for randomized-only adaptation at fixed compute."""

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.target_039.domain_heads.measure import (
    BATCH,
    CACHE,
    EPOCHS,
    FIT_END,
    KEYS,
    R02,
    TUNE_END,
    FeedLoss,
    ResidualHeads,
    checked_scores,
    evaluate_arm,
    load_part,
    normalize,
    ordinal,
    paired_bootstrap,
    per_feed_ndcg,
    train,
)

SEEDS = (666, 2026)
FEEDS_PER_PASS = 9847
FEED_VISITS = FEEDS_PER_PASS * EPOCHS
SUFFIX_TARGET = 2400


def read(cache):
    x_p = np.concatenate([load_part(cache, f"production-{i}")[1] for i in range(3)])
    mean = x_p.mean(axis=0, dtype=np.float64).astype(np.float32)
    spread = x_p.std(axis=0, dtype=np.float64).astype(np.float32).clip(min=1e-5)
    del x_p
    frame, unscaled = load_part(cache, "validation")
    layout = FeedLoss(frame)
    dates = frame["timestamp"].to_numpy()[layout.starts]
    old = dates <= FIT_END
    tune = (dates > FIT_END) & (dates <= TUNE_END)
    late = dates > TUNE_END
    if [int(m.sum()) for m in (old, tune, late)] != [7543, 2069, 4811]:
        raise ValueError("Wrong chronological fit/tune/late split")
    timestamps, frequency = np.unique(dates[late], return_counts=True)
    after = late.sum() - frequency.cumsum()
    cutoff = int(timestamps[np.argmin(abs(after - SUFFIX_TARGET))])
    after_fit = np.repeat(~old, layout.counts)
    if np.any(frame["timestamp"].to_numpy()[after_fit] <= FIT_END):
        raise ValueError("Feed rows are not aligned to the chronology")
    values = normalize(np.array(unscaled, copy=True), mean, spread)
    packed = {
        "hidden": values,
        "fixed": frame["raw"].to_numpy(),
        "randomized": np.ones(len(frame), dtype=bool),
        "target": layout.target,
        "counts": layout.counts,
        "starts": layout.starts,
    }
    return packed, frame.filter(after_fit), values[after_fit], dates, cutoff


def subsets(dates, cutoff, rng):
    old = rng.permutation(np.flatnonzero(dates <= FIT_END))
    new_1 = np.flatnonzero((dates > FIT_END) & (dates <= TUNE_END))
    new_2 = np.flatnonzero((dates > FIT_END) & (dates <= cutoff))
    added = {}
    for k, latest in (("9612", new_1), ("max", new_2)):
        added[f"replace_{k}"] = np.r_[old[: len(old) - len(latest)], latest]
        added[f"full_{k}"] = np.r_[old, latest]
    return {"old_1886": old[:1886], "old_3771": old[:3771], "old_7543": old, **added}


def schedule(selected, permutations):
    membership = np.zeros(permutations.shape[1], dtype=bool)
    membership[selected] = True
    stream = permutations[membership[permutations]][:FEED_VISITS]
    if len(stream) != FEED_VISITS or not np.array_equal(
        np.unique(stream), np.sort(selected)
    ):
        raise ValueError("Schedule lost a selected feed")
    return tuple(stream.reshape(EPOCHS, FEEDS_PER_PASS))


def reference(frame, reference_dir):
    order = frame.select(KEYS).with_row_index("row").sort(KEYS)["row"].to_numpy()
    frame = frame[order].with_columns(
        pl.col(KEYS).cast(pl.Int64),
        (pl.col("timestamp") <= TUNE_END).alias("tuning"),
    )
    baseline = checked_scores(
        reference_dir / "ensemble-validation.parquet", frame, labels=True
    )
    feed, item, labels = (frame[k].to_numpy() for k in (*KEYS, "target"))
    feeds, starts = np.unique(feed, return_index=True)
    users = frame["user_id"].to_numpy()[starts]
    users = np.where(users > 0, users, -feeds - 1)
    times = frame["timestamp"].to_numpy()[starts]
    original = per_feed_ndcg(feed, labels, baseline["score"].to_numpy())[1]

    def score(values):
        ranks = ordinal(feed, item, values[order])
        return per_feed_ndcg(feed, labels, ranks)[1]

    return score, original, times, users, feeds


def run(cache, ref, output, threads, per_feed_path=None):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    pack, held, x, times, cutoff = read(cache)
    score, r02, ev_times, users, feed_ids = reference(held, ref)
    raw = held["raw"].to_numpy()
    arms_by_seed, notes = {}, {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        initial = ResidualHeads()
        rng = np.random.default_rng(seed)
        selected = subsets(times, cutoff, rng)
        cycles = int(np.ceil(FEED_VISITS / min(map(len, selected.values()))))
        common = np.asarray([rng.permutation(len(times)) for _ in range(cycles)])
        arms_by_seed[seed] = {"archived_raw": score(raw), "r02": r02}
        notes[seed] = {}
        for arm, chosen in selected.items():
            print(
                json.dumps({"seed": seed, "arm": arm, "unique_fit_feeds": len(chosen)}),
                flush=True,
            )
            orders = schedule(chosen, common)
            network = copy.deepcopy(initial)
            fit = train(network, pack, orders, False)
            arms_by_seed[seed][arm] = score(evaluate_arm(network, x, raw, False))
            stream = np.concatenate(orders)
            notes[seed][arm] = {
                "unique_fit_feeds": len(chosen),
                "unique_fit_candidates": int(pack["counts"][chosen].sum()),
                "candidate_visits": int(pack["counts"][stream].sum()),
                "train_last_timestamp": int(times[chosen].max()),
                "feed_order_sha256": hashlib.sha256(stream.tobytes()).hexdigest(),
                "fit": fit,
            }

    scale = [("old_3771", "old_1886"), ("old_7543", "old_3771"), ("old_7543", "r02")]
    standard = [
        ("full_9612", "old_7543"),
        ("replace_9612", "old_7543"),
        ("full_9612", "replace_9612"),
        ("full_9612", "r02"),
    ]
    expanded = [
        ("full_max", "old_7543"),
        ("replace_max", "old_7543"),
        ("full_max", "replace_max"),
        ("full_max", "full_9612"),
        ("full_max", "r02"),
    ]
    results = {}
    score_names = ("r02", "archived_raw", "old_1886", "old_3771", "old_7543")
    more_names = (*score_names, "replace_9612", "full_9612")
    for wave, targets, names, contrasts in (
        ("tune", ev_times <= TUNE_END, score_names, scale),
        ("late", ev_times > TUNE_END, more_names, scale + standard),
        (
            "late_suffix",
            ev_times > cutoff,
            (*more_names, "replace_max", "full_max"),
            scale + standard + expanded,
        ),
    ):
        for seed, stats in notes.items():
            if any(
                arm in stats
                and stats[arm]["train_last_timestamp"] >= ev_times[targets].min()
                for arm in names
            ):
                raise ValueError(f"Overlapping fit and evaluation for {wave}, {seed}")
        by_seed = {
            seed: {arm: arms[arm][targets] for arm in names}
            for seed, arms in arms_by_seed.items()
        }
        average = {
            arm: np.mean([m[arm] for m in by_seed.values()], axis=0) for arm in names
        }
        results[wave] = {
            "feeds": int(targets.sum()),
            "timestamp_first": int(ev_times[targets].min()),
            "timestamp_last": int(ev_times[targets].max()),
            "ndcg": {arm: float(values.mean()) for arm, values in average.items()},
            "by_seed": {
                seed: {arm: float(values.mean()) for arm, values in arms.items()}
                for seed, arms in by_seed.items()
            },
            "comparisons": {
                f"{a}_minus_{b}": paired_bootstrap(
                    average[a] - average[b], users[targets]
                )
                for a, b in contrasts
            },
        }
    report = {
        "scope": "production seed 666 cached hidden vectors",
        "training": notes,
        "config": {
            "feed_visits": FEED_VISITS,
            "updates": EPOCHS * int(np.ceil(FEEDS_PER_PASS / BATCH)),
            "late_suffix_cutoff": cutoff,
            "seeds": SEEDS,
        },
        "evaluation": results,
    }
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if per_feed_path is not None:
        use = ev_times > cutoff
        averages = {
            name: np.mean([arms[name][use] for arms in arms_by_seed.values()], axis=0)
            for name in ("old_7543", "full_max", "replace_max", "r02")
        }
        pl.DataFrame({"feed_id": feed_ids[use], "timestamp": ev_times[use], "user_cluster": users[use],
                      **averages}).write_parquet(per_feed_path, compression="zstd")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--reference", type=Path, default=R02)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-feed", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    run(args.cache, args.reference, args.output, args.threads, args.per_feed)
