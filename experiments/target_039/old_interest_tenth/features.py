"""Measure how distinct each challenger's old semantic matches are inside its own slate."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.error_led_signal.recurrence import RECENT, VAL
from experiments.target_039.learner.context import retrieve, vectors
from experiments.target_039.learner.fit import KEYS

WORK = Path("/tmp/avito-old-interest-tenth")
CANDIDATES = Path("/tmp/avito-old-interest-duel/candidates.parquet")
FEATURES = ["anchor_inverse_frequency", "anchor_exclusive_fraction", "anchor_first_share",
            "anchor_match_margin", "anchor_soft_share", "anchor_vote_share"]
MATCH = .85
TEMPERATURE = .05


def anchor_features(challengers, cv, history, hv):
    """Normalized vectors. Deduplicate across the full available history before taking its old suffix."""
    known = np.flatnonzero((history > 0) & hv.any(axis=1))
    _, first = np.unique(history[known], return_index=True)
    pos = known[first]
    pos = pos[pos >= RECENT]
    n = len(challengers)
    empty = np.zeros((n, len(FEATURES)), dtype=np.float32)
    if not len(pos):
        return empty, np.zeros(n, dtype=np.int32)
    sim = cv @ hv[pos].T
    valid = (challengers[:, None] != history[pos]) & (challengers[:, None] > 0) & cv.any(axis=1)[:, None]
    match = valid & (sim >= MATCH)
    number = match.sum(axis=1)
    used = match.any(axis=0)
    if not used.any():
        return empty, number
    match, valid, sim = match[:, used], valid[:, used], sim[:, used]
    frequency = match.sum(axis=0)
    count = number.clip(min=1)
    effective = np.where(valid, sim, -3.)
    best = effective.max(axis=0)
    nearest = match & np.isclose(effective, best, atol=1e-6, rtol=0)
    vote = nearest / nearest.sum(axis=0)
    weight = np.where(valid, np.exp((effective - best) / TEMPERATURE), 0.)
    weight /= weight.sum(axis=0)
    margin = np.zeros_like(sim)
    if n > 1:
        # For a unique winner the opponent is the runner-up. For every other candidate it is the winner.
        second = np.partition(effective, -2, axis=0)[-2]
        alternative = np.where(effective == best, second, best)
        margin = np.where(match & (alternative > -3.), effective - alternative, 0.)
    features = np.column_stack([
        (match / frequency).sum(axis=1) / count,
        (match & (frequency == 1)).sum(axis=1) / count,
        vote.sum(axis=1) / count,
        margin.sum(axis=1) / count,
        (weight * match).sum(axis=1) / count,
        vote.sum(axis=1) / len(frequency),
    ])
    if not np.isclose(features[:, -1].sum(), 1., rtol=1e-6):
        raise ValueError("Votes do not sum to one within the feed")
    return np.round(features, 6).astype(np.float32), number


def materialize(output):
    pool = (pl.scan_parquet(CANDIDATES).filter((pl.col("rank") > 10) & pl.col("raw_old_only"))
            .select(*KEYS, "wave").sort(KEYS).collect())
    feed, item = (pool[k].to_numpy() for k in KEYS)
    ids, starts, counts = np.unique(feed, return_index=True, return_counts=True)
    spans = dict(zip(ids.tolist(), zip(starts, starts + counts)))
    values = np.empty((len(pool), len(FEATURES)), np.float32)
    support = np.full(len(pool), -1, np.int32)
    book = vectors(VAL)
    columns = ["feed_id", "item_id", "item_id__embedding_idx", "history__item_id",
               "history__item_id__embedding_idx"]
    for path in sorted((VAL / "impressions").glob("*.parquet")):
        for fid, raw_ids, indices, raw_history, history_indices in pl.read_parquet(path, columns=columns).iter_rows():
            if fid not in spans:
                continue
            a, b = spans.pop(fid)
            current = item[a:b]
            raw_ids = np.asarray(raw_ids)
            order = np.argsort(raw_ids)
            selected = order[np.searchsorted(raw_ids[order], current)]
            np.testing.assert_array_equal(raw_ids[selected], current)
            cv, _ = retrieve(book, np.asarray(indices)[selected])
            hv, _ = retrieve(book, np.asarray(history_indices)[:256])
            values[a:b], support[a:b] = anchor_features(current, cv, np.asarray(raw_history)[:256], hv)
    if spans or (support < 0).any() or not np.isfinite(values).all():
        raise ValueError("Missing or non-finite feature rows")
    result = pool.select(KEYS).with_columns(*[pl.Series(f, values[:, j]) for j, f in enumerate(FEATURES)])
    coverage = pool.with_columns(pl.Series("supported", support > 0)).group_by("wave").agg(
        pl.len().alias("rows"), pl.col("feed_id").n_unique().alias("feeds"), pl.col("supported").sum()
    ).sort("wave")
    if result.select(KEYS).n_unique() != result.height or coverage["rows"].to_list() != [109400, 30531, 68682]:
        raise ValueError("Unexpected challenger population")
    output.parent.mkdir(exist_ok=True, parents=True)
    partial = output.with_suffix(".partial")
    result.write_parquet(partial, compression="zstd")
    partial.replace(output)
    summary = {"sha256": digest(output), "features": FEATURES, "coverage": coverage.to_dicts(),
               "old_cosine_threshold": MATCH, "softmax_temperature": TEMPERATURE,
               "feature_order": "Mean inverse number of matching challengers, fraction exclusive, mean fraction of nearest votes, mean cosine margin to best alternative, mean softmax share, share of votes across all matched old anchors. First five summarize the challenger's own distinct matching old IDs."}
    (HERE / "features.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=WORK / "features.parquet")
    materialize(parser.parse_args().output)
