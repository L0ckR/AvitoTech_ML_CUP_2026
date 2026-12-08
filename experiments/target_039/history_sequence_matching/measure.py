"""Match the order of the latest history to contexts preceding similar past items."""

import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import polars as pl
from scipy.special import ndtri

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.target_039.retrieval.measure import (
    FIT_END, R02, TUNE_END, VAL, fit_logit, item_vectors, load_scores, load_vectors, ordinal, unit,
)
from experiments.target_039.terminal_mask.measure import evaluate

KEYS = ("feed_id", "item_id")
NUMERIC = tuple(f"f{i}" for i in range(1, 6))
CANDIDATES = ("item_id", "item_id__embedding_idx", "category_id", "target", *NUMERIC)
HISTORY = ("history__item_id", "history__item_id__embedding_idx", "history__category_id")
LIMIT = 128
RECENT = 8
FIRST_ANCHOR = 16
TOP = 4
SEED = 666
ARMS = ("unordered", "ordered", "shuffled")


def contexts(history, event_ids, feed_id):
    positions = np.arange(FIRST_ANCHOR, len(history) - RECENT)
    older_positions = positions[:, None] + np.arange(1, RECENT + 1)
    valid = history.any(axis=1)
    present = valid[positions] & valid[older_positions].all(axis=1)
    distinct = (event_ids[positions, None] != event_ids[older_positions]).all(axis=1)
    selected = positions[present & distinct]
    # Use an item at most once as an anchor, at its first supported occurrence.
    selected = selected[np.sort(np.unique(event_ids[selected], return_index=True)[1])]
    window = history[selected[:, None] + np.arange(1, RECENT + 1)]
    rng = np.random.default_rng(int(feed_id) ^ SEED)
    permutation = rng.random((len(selected), RECENT)).argsort(axis=1)
    permuted = window[np.arange(len(selected))[:, None], permutation]
    recent = history[:RECENT]
    recent_halves = unit(recent.reshape(2, 4, -1).sum(axis=1))

    def ordered_similarity(events):
        historical_halves = unit(events.reshape(len(selected), 2, 4, history.shape[1]).sum(axis=2))
        return (historical_halves * recent_halves).sum(axis=2).mean(axis=1)

    return selected, np.column_stack((unit(window.sum(axis=1)) @ unit(recent.sum(axis=0)),
                                      ordered_similarity(window), ordered_similarity(permuted)))


def history_features(feeds, vectors):
    total = int(feeds["item_id"].list.len().sum())
    shared = np.zeros((total, 11), dtype=np.float32)
    features = np.zeros((total, 3, 2), dtype=np.float32)
    cursor = 0
    history_anchors = 0
    supported_feeds = 0
    query = feeds.select("feed_id", "user_embedding", *CANDIDATES[:3], *HISTORY)
    for feed, user, items, indices, categories, event_ids, event_idx, event_cat in query.iter_rows():
        items, categories, event_ids, event_cat = map(np.asarray, (items, categories, event_ids, event_cat))
        c = item_vectors(indices, items, vectors)
        h = item_vectors(event_idx, event_ids, vectors)
        rows = slice(cursor, cursor + len(items))
        dest = shared[rows]
        dest[:, 0] = c @ unit(np.asarray(user, dtype=np.float32))
        cursor += len(items)
        valid = h.any(axis=1)
        if not valid.any():
            continue
        similarity = c @ h.T
        dest[:, 1] = similarity[:, valid].max(axis=1)
        dest[:, 2] = similarity[:, valid].mean(axis=1)
        for left, right, column in ((0, 8, 3), (8, 32, 4), (32, 128, 5)):
            present = valid[left:right]
            if present.any():
                dest[:, column] = similarity[:, left:right][:, present].max(axis=1)
        if len(h) <= FIRST_ANCHOR + RECENT or not valid[:RECENT].all():
            continue
        anchors, context_similarity = contexts(h, event_ids, feed)
        if not len(anchors):
            continue
        history_anchors += len(anchors)
        related = similarity[:, anchors]
        exact = items[:, None] == event_ids[anchors]
        eligible = (categories[:, None] == event_cat[anchors]) & ~exact & c.any(axis=1)[:, None]
        best = np.argsort(-np.where(eligible, related, -np.inf), axis=1, kind="stable")[:, :TOP]
        taken = np.take_along_axis(eligible, best, axis=1)
        active = taken.any(axis=1)
        if not active.any():
            continue
        supported_feeds += 1
        valid_top = taken[active]
        chosen = best[active]
        affinity = np.take_along_axis(related[active], chosen, axis=1)
        strongest = affinity[:, 0]
        logits = np.where(valid_top, 8 * (affinity - strongest[:, None]), -np.inf)
        weight = np.exp(logits)
        weight /= weight.sum(axis=1, keepdims=True)
        dest[active, 6] = 1
        dest[active, 7] = strongest
        dest[active, 8] = (weight * affinity).sum(axis=1)
        dest[active, 9] = np.log1p(eligible[active].sum(axis=1))
        dest[active, 10] = (weight * np.log1p(anchors[chosen])).sum(axis=1)
        context = context_similarity[chosen]
        local = features[rows]
        local[active, :, 0] = (weight[:, :, None] * context).sum(axis=1)
        joint = np.where(valid_top[:, :, None], affinity[:, :, None] + 0.5 * context, -np.inf)
        local[active, :, 1] = joint.max(axis=1) - strongest[:, None]
    if cursor != total or not (np.isfinite(shared).all() and np.isfinite(features).all()):
        raise ValueError("Incomplete sequence features")
    result = feeds.select("feed_id", "user_id", "timestamp", *CANDIDATES).explode(CANDIDATES)
    ordering = result.with_row_index("row").sort(KEYS)["row"].to_numpy()
    return result[ordering], shared[ordering], features[ordering], {
        "available_anchor_occurrences": history_anchors, "feeds_with_supported_candidates": supported_feeds,
    }


def train_and_evaluate(frame, data, shared, branches):
    feed, item, user, time_values, label = (frame[name].to_numpy() for name in (*KEYS, "user_id", "timestamp", "target"))
    fit = time_values <= FIT_END
    reference = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(KEYS)
    if not reference.select(*KEYS, "target").equals(frame.filter(~fit).select(*KEYS, "target")):
        raise ValueError("Held-out labeled keys must exactly match the official r02 archive")
    ranks = np.empty(len(frame), dtype=np.float32)
    for flag in (True, False):
        use = fit == flag
        scores = load_scores(frame.filter(use), flag)
        aggregate = np.stack([ordinal(feed[use], item[use], score) for score in scores.T]).sum(axis=0)
        ranks[use] = ordinal(feed[use], item[use], aggregate)
    np.testing.assert_array_equal(ranks[~fit], reference["score"].to_numpy())
    fit_only = fit & ((user <= 0) | ~np.isin(user, user[~fit]))
    _, starts, counts = np.unique(feed[fit_only], return_index=True, return_counts=True)
    _, widths = np.unique(feed, return_counts=True)
    rank = ndtri((ranks - 0.5) / np.repeat(widths, widths))
    numeric = np.nan_to_num(frame.select(NUMERIC).to_numpy(), nan=0, posinf=0, neginf=0)
    base = np.column_stack((rank, shared, numeric, branches[:, 0]))
    predicted = {}
    coefficient = {}
    for j, arm in enumerate(ARMS):
        features = base if j == 0 else np.column_stack((base, branches[:, j]))
        scale = features[fit_only].std(axis=0).clip(min=0.025)
        coefficients = fit_logit(features[fit_only] / scale, starts, counts, label[fit_only])
        coefficient[arm] = coefficients.tolist()
        predicted[arm] = frame.filter(~fit).select(*KEYS, "target").with_columns(
            pl.Series("score", (features[~fit] / scale) @ coefficients))
    comparisons = (("ordered", "unordered"), ("ordered", "shuffled"), ("ordered", "r02"),
                   ("preserve_sid_ordered", "preserve_sid_shuffled"),
                   ("preserve_sid_ordered", "preserve_sid_unordered"), ("preserve_sid_ordered", "sid"))
    held = data.feeds.filter(pl.col("timestamp") > FIT_END).sort("feed_id")
    segments = held.select("feed_id", (pl.col("width") <= 50).alias("short"))
    report = evaluate(data, predicted, comparisons, segments)
    coverage = {}
    for name, use in (("early", ~fit & (time_values <= TUNE_END)), ("late", time_values > TUNE_END)):
        supported = use & (shared[:, 6] > 0)
        coverage[name] = {"candidates": int(use.sum()), "positives": int(label[use].sum()),
                          "covered_candidates": int(supported.sum()), "covered_positives": int(label[supported].sum())}
    return {
        "fit_feeds": len(starts), "fit_rows": int(fit_only.sum()), "coefficients": coefficient,
        "coverage": coverage, "splits": report,
    }


def run():
    started = time.monotonic()
    paths = sorted((VAL / "impressions").glob("*.parquet"))
    feeds = (pl.scan_parquet(paths).select("feed_id", "user_id", "timestamp", "user_embedding", *CANDIDATES,
                                          *(pl.col(name).list.head(LIMIT) for name in HISTORY))
             .sort("feed_id").collect())
    if len(feeds) != 14423 or feeds["feed_id"].n_unique() != len(feeds):
        raise ValueError("Expected the full randomized validation archive")
    frame, shared, features, support = history_features(feeds, load_vectors(VAL))
    print(json.dumps(support), flush=True)
    meta = feeds.select("feed_id", "user_id", "timestamp", pl.col("item_id").list.len().alias("width"))
    report = train_and_evaluate(frame, SimpleNamespace(feeds=meta), shared, features)
    return {**report, "support": support, "elapsed_seconds": time.monotonic() - started}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n")
