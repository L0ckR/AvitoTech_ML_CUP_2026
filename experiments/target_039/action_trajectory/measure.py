"""Predict continued activity on a listing from only events before its entry."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.stats import rankdata

HORIZON, CONTEXT = 8, 32
SEED = 20261119
FIT_END = int(datetime(2026, 9, 12, tzinfo=timezone.utc).timestamp())
HOLD_START = int(datetime(2026, 9, 17, tzinfo=timezone.utc).timestamp())
FIELDS = ("item_id", "item_id__embedding_idx", "category_id", "event_type", "event_source")
MODELS = ("untyped", "action", "history-placebo", "target-placebo")
BASE_WIDTH = 18


def unit_vectors(store, indices):
    indices = np.asarray(indices, dtype=np.int64)
    valid = indices >= 0
    result = np.zeros((*indices.shape, store.shape[1]), dtype=np.float32)
    result[valid] = store[indices[valid]]
    return result / np.maximum(np.linalg.norm(result, axis=-1, keepdims=True), 1e-12)


def summarize(affinity, mask):
    count = mask.sum(1)
    nearest = np.max(affinity, where=mask, initial=-1.0, axis=1)
    return np.column_stack(
        (count, (affinity * mask).sum(1) / np.maximum(1, count), np.where(count > 0, nearest, 0))
    )


def transition_flags(items, types, sources):
    seen = {}
    repeated = np.zeros(len(items), dtype=bool)
    changed = repeated.copy()
    source_changed = repeated.copy()
    for index in range(len(items) - 1, -1, -1):
        item = items[index]
        if item <= 0:
            continue
        previous = seen.get(item)
        if previous is not None:
            repeated[index] = True
            last_type, last_source = previous
            changed[index] = types[index] > 0 and last_type > 0 and types[index] != last_type
            source_changed[index] = sources[index] > 0 and last_source > 0 and sources[index] != last_source
        seen[item] = types[index], sources[index]
    return repeated, changed, source_changed


def candidate_features(categories, vectors, past_items, past_categories, past_types, past_sources, past_vectors):
    """Rows map to unseen candidates. Passed history must be newest first."""
    positions = np.arange(len(past_items))
    affinity = vectors @ past_vectors.T
    valid = (past_items > 0) & np.any(past_vectors != 0, axis=1)
    category_match = categories[:, None] == past_categories
    usable = valid & np.any(vectors != 0, axis=1)[:, None]
    same_category = usable & category_match
    repeats, typed_change, source_change = transition_flags(past_items, past_types, past_sources)
    base = np.column_stack((
        categories,
        np.full(len(categories), len(past_items)),
        np.any(vectors != 0, axis=1),
        *(summarize(affinity, mask) for mask in (
            usable, same_category, usable & (positions < 8), same_category & (positions < 8), usable & repeats,
        )),
    ))
    action = np.column_stack([
        summarize(affinity, mask & active)
        for mask in (usable, same_category)
        for active in (past_types == 1, past_types > 1, typed_change, source_change)
    ])
    return np.column_stack((base, action)).astype(np.float32)


def matched_history(categories, types, sources, rng):
    shuffle = np.arange(len(categories))
    strata = categories.astype(np.int32) * 4 + np.arange(len(categories)) // 8
    for key in np.unique(strata):
        positions = np.flatnonzero(strata == key)
        shuffle[positions] = rng.permutation(positions)
    return types[shuffle], sources[shuffle]


def sample_anchors(items, categories, types, rng, limit):
    # Oldest occurrence in the full available history defines observed entry.
    first = {item: index for index, item in enumerate(items) if item > 0}
    eligible = [
        index for index in first.values()
        if HORIZON <= index < len(items) - CONTEXT and categories[index] > 0 and types[index] == 1
    ]
    return np.sort(rng.choice(eligible, min(limit, len(eligible)), replace=False))


def collect(paths, store, modulus, cap):
    rng = np.random.default_rng(SEED)
    fit, hold = [], []
    seen = set()
    for path in paths:
        data = (
            pl.scan_parquet(path)
            .select("feed_id", "timestamp", "user_id", *(f"history__{key}" for key in FIELDS))
            .filter((pl.col("feed_id") % modulus == 0) & (pl.col("user_id") > 0))
            .sort("timestamp", "feed_id")
            .collect()
        )
        for _, timestamp, user, *hist in data.iter_rows():
            if timestamp < FIT_END and user % 7 < 5:
                fold = fit
            elif timestamp >= HOLD_START and user % 7 >= 5:
                fold = hold
            else:
                continue
            if user in seen or len(hist[0]) <= HORIZON + CONTEXT:
                continue
            items, indices, categories, types, sources = map(np.asarray, hist)
            anchors = sample_anchors(items, categories, types, rng, cap)
            seen.add(user)
            if not anchors.size:
                continue
            vectors = unit_vectors(store, indices)
            for anchor in anchors:
                past = slice(anchor + 1, anchor + 1 + CONTEXT)
                future = slice(anchor - HORIZON, anchor)
                continuing = np.any((items[future] == items[anchor]) & (types[future] > 1))
                shuffled_types, shuffled_sources = matched_history(
                    categories[past], types[past], sources[past], rng
                )
                c = categories[anchor : anchor + 1]
                v = vectors[anchor : anchor + 1]
                x = candidate_features(c, v, items[past], categories[past], types[past], sources[past], vectors[past])
                placebo = candidate_features(
                    c, v, items[past], categories[past], shuffled_types, shuffled_sources, vectors[past]
                )
                fold.append((user, timestamp // 86400, int(continuing), x[0], placebo[0]))
    return tuple(zip(*fit, strict=True)), tuple(zip(*hold, strict=True))


def target_control(labels, days, features):
    rng = np.random.default_rng(SEED)
    category = features[:, 0].astype(np.int32)
    cosine_bin = np.clip(np.floor(features[:, 8] * 10), -10, 10).astype(np.int32)
    strata = (np.asarray(days) * 128 + category) * 21 + cosine_bin
    result = labels.copy()
    order = np.argsort(strata, kind="stable")
    for indices in np.split(order, np.flatnonzero(np.diff(strata[order])) + 1):
        result[indices] = labels[rng.permutation(indices)]
    return result


def loss(labels, scores):
    scores = np.clip(scores, 1e-7, 1 - 1e-7)
    return -np.where(labels, np.log(scores), np.log1p(-scores))


def summarize_split(users, labels):
    return {"users": len(set(users)), "candidates": len(labels), "positive": int(sum(labels))}


def paired_loss(control_loss, action_loss, users):
    _, inverse = np.unique(users, return_inverse=True)
    amounts = np.bincount(inverse)
    differences = np.bincount(inverse, weights=control_loss - action_loss)
    rng = np.random.default_rng(SEED)
    draw = rng.integers(0, len(amounts), (2500, len(amounts)))
    boot = differences[draw].sum(1) / amounts[draw].sum(1)
    return {
        "log_loss_gain": float(differences.sum() / amounts.sum()),
        "user_bootstrap_ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
    }


def measure(args):
    inventory = json.loads(args.manifest.read_text())
    paths = [inventory[name]["path"] for name in sorted(inventory)]
    store = np.memmap(args.embedding_store, dtype=np.int8, mode="r").reshape(-1, 128)
    fit, hold = collect(paths, store, args.sample_modulus, args.max_entries_per_user)
    if not fit or not hold:
        raise ValueError("At least one eligible history in each chronological partition is required")
    fit_users, fit_days, labels, x, fakes = map(np.asarray, fit)
    hold_users, _, held_labels, x_hold, fake_hold = map(np.asarray, hold)
    if set(fit_users) & set(hold_users):
        raise ValueError("Unexpected users present in both splits")
    shuffled = target_control(labels, fit_days, x)
    result = {
        "shards": len(paths),
        "sample_modulus": args.sample_modulus,
        "max_entries_per_user": args.max_entries_per_user,
        "fit_end_exclusive_utc": datetime.fromtimestamp(FIT_END, tz=timezone.utc).isoformat(),
        "hold_start_inclusive_utc": datetime.fromtimestamp(HOLD_START, tz=timezone.utc).isoformat(),
        "fit": summarize_split(fit_users, labels),
        "hold": summarize_split(hold_users, held_labels),
        "history_placebo_changed": float(np.any(x_hold != fake_hold, axis=1).mean()),
        "target_placebo_changed": float((shuffled != labels).mean()),
        "models": {},
    }
    losses = {}
    for name, training, testing, target in zip(
        MODELS,
        (x[:, :BASE_WIDTH], x, fakes, x),
        (x_hold[:, :BASE_WIDTH], x_hold, fake_hold, x_hold),
        (labels, labels, labels, shuffled),
        strict=True,
    ):
        data = lgb.Dataset(training, label=target)
        model = lgb.train({
            "objective": "binary", "learning_rate": 0.07, "num_leaves": 24, "min_data_in_leaf": 128,
            "verbosity": -1, "num_threads": args.threads, "seed": SEED, "force_col_wise": True,
        }, data, num_boost_round=110)
        p = model.predict(testing, num_threads=args.threads)
        losses[name] = loss(held_labels, p)
        positives = int(held_labels.sum())
        auc = (rankdata(p)[held_labels == 1].sum() - positives * (positives + 1) / 2) / (
            positives * (len(held_labels) - positives)
        )
        result["models"][name] = {"loss": float(losses[name].mean()), "auc": float(auc)}
        if args.model_dir is not None:
            args.model_dir.mkdir(parents=True, exist_ok=True)
            model.save_model(str(args.model_dir / f"{name}.txt"))
    result["paired"] = {
        name: paired_loss(losses[name], losses["action"], hold_users) for name in MODELS if name != "action"
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--embedding-store", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--sample-modulus", type=int, default=23)
    parser.add_argument("--max-entries-per-user", type=int, default=16)
    parser.add_argument("--threads", type=int, choices=(1, 2, 3), default=3)
    measure(parser.parse_args())
