"""Compare variable-length history episodes with evenly spaced history windows."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from measure import (
    FIT_END, HISTORY, KEYS, R02, TUNE_END, VAL, design, fit_logit, item_vectors,
    load_vectors, ordinal, paired_statistics, per_feed_ndcg, unit,
)

LOOKBACK = 96
WINDOW = 12
SIGNALS = ("peak", "category_peak", "recent")
MODES = ("fixed", "adaptive")


def boundaries(events):
    n = len(events)
    segments = max(1, (n + WINDOW - 1) // WINDOW)
    fixed = np.linspace(0, n, segments + 1, dtype=int)
    if segments == 1:
        return fixed, fixed
    cutoff = np.arange(4, n - 3)
    summed = np.vstack([np.zeros((1, events.shape[1])), np.cumsum(events, axis=0)])
    before = unit(summed[cutoff] - summed[cutoff - 4])
    after = unit(summed[cutoff + 4] - summed[cutoff])
    continuity = (before * after).sum(1)
    cuts = [0, n]
    for index in np.argsort(continuity, kind="stable"):
        point = cutoff[index]
        if min(abs(point - old) for old in cuts) >= 4:
            cuts.append(point)
        if len(cuts) == segments + 1:
            break
    if len(cuts) != segments + 1:
        raise ValueError("Could not form all planned history episodes")
    return fixed, np.sort(cuts)


def summarize(items, category, history, history_category, cuts):
    if not len(history):
        return np.zeros((len(items), len(SIGNALS)), dtype=np.float32)
    normalized = unit(np.add.reduceat(history, cuts[:-1], axis=0))
    cosine = items @ normalized.T
    same_category_peak = np.zeros(len(items), dtype=np.float32)
    for code in np.intersect1d(category, history_category):
        if code <= 0:
            continue
        subset = category == code
        category_history = history * (history_category == code)[:, None]
        sums = np.add.reduceat(category_history, cuts[:-1], axis=0)
        contains = sums.any(1)
        if contains.any():
            same_category_peak[subset] = (items[subset] @ unit(sums[contains]).T).max(1)
    age_weight = np.exp2(-cuts[:-1] / 16.0)
    return np.column_stack((cosine.max(1), same_category_peak, cosine @ (age_weight / age_weight.sum()))).astype(np.float32)


def candidate_table():
    vectors = load_vectors(VAL)
    frame = pl.scan_parquet(VAL / "impressions/*.parquet").select(
        "feed_id", "user_id", "timestamp", "item_id", "item_id__embedding_idx",
        "category_id", "target", *(pl.col(name).list.head(LOOKBACK) for name in HISTORY),
    ).sort("feed_id").collect()
    output = []
    changed = 0
    for feed, user, timestamp, ids, indices, category, target, history_ids, indices_h, category_h in frame.iter_rows():
        history = item_vectors(indices_h, history_ids, vectors)
        observed = history.any(1)
        history = history[observed]
        items = item_vectors(indices, ids, vectors)
        category = np.asarray(category)
        history_category = np.asarray(category_h)[observed]
        fixed, adaptive = boundaries(history)
        changed += int(not np.array_equal(fixed, adaptive))
        signals = {
            f"{mode}_{name}": value for mode, cuts in zip(MODES, (fixed, adaptive))
            for name, value in zip(SIGNALS, summarize(items, category, history, history_category, cuts).T)
        }
        n = len(ids)
        output.append(pl.DataFrame({
            "feed_id": np.full(n, feed, dtype=np.int32), "item_id": np.asarray(ids, dtype=np.int32),
            "user_id": np.full(n, user, dtype=np.int32), "timestamp": np.full(n, timestamp, dtype=np.int32),
            "target": np.asarray(target, dtype=np.int8), **signals,
        }))
    return pl.concat(output).sort(KEYS), changed


def main(output):
    table, changed = candidate_table()
    train = table.filter(pl.col("timestamp") <= FIT_END)
    held = table.filter(pl.col("timestamp") > FIT_END)
    columns = tuple(f"{mode}_{name}" for mode in MODES for name in SIGNALS)
    train_x, _, train_starts, train_sizes = design(train, True, columns)
    val_x, original_ranks, starts, _ = design(held, False, columns)
    feed, item, labels, timestamp, user = (held[x].to_numpy() for x in (*KEYS, "target", "timestamp", "user_id"))
    baseline = ordinal(feed, item, original_ranks)
    archived = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(KEYS)
    if not archived.select(*KEYS, "target").equals(held.select(*KEYS, "target")):
        raise ValueError("Unexpected official randomized validation keys")
    np.testing.assert_array_equal(archived["score"], baseline)
    scores = {"r02": baseline}
    weights = {}
    for name, extra in (("calibration", []), ("fixed", [5, 6, 7]), ("adaptive", [8, 9, 10])):
        selected = [*range(5), *extra]
        weights[name] = fit_logit(train_x[:, selected], train_starts, train_sizes, train["target"].to_numpy())
        scores[name] = ordinal(feed, item, val_x[:, selected] @ weights[name])
    values = {name: per_feed_ndcg(feed, labels, s)[1] for name, s in scores.items()}
    users = np.where(user[starts] > 0, user[starts], -feed[starts].astype(np.int64) - 1)
    early = timestamp[starts] <= TUNE_END
    result = {
        "changed_episode_boundaries_feeds": changed,
        "fit_feeds": len(train_starts),
        "coefficients": {name: value.tolist() for name, value in weights.items()},
        "metrics": {},
    }
    for split, mask in (("early", early), ("late", ~early)):
        result["metrics"][split] = {
            "ndcg": {name: float(value[mask].mean()) for name, value in values.items()},
            "contrasts": {
                f"{a}_vs_{b}": paired_statistics((values[a] - values[b])[mask], users[mask])
                for a, b in (("adaptive", "r02"), ("fixed", "r02"), ("adaptive", "fixed"), ("adaptive", "calibration"))
            },
        }
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    main(cli.parse_args().output)
