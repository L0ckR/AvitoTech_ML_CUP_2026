"""Check analogical sequence scores on the newest event withheld from past histories."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.neural_fulltrain_20261117.compare import paired_bootstrap
from experiments.target_039.history_sequence_matching.measure import (
    ARMS, FIRST_ANCHOR, HISTORY, LIMIT, NUMERIC, RECENT, SEED, contexts, history_features,
)
from experiments.target_039.retrieval.measure import TRAIN, fit_logit, item_vectors, load_vectors, unit
from experiments.target_039.user_state_transition.regression import CUT


def samples():
    files = sorted((TRAIN / "impressions").glob("*.parquet"))
    if len(files) != 16:
        raise ValueError("Expected the sixteen local production shards")
    frame = pl.concat([
        pl.scan_parquet(path).filter(pl.col("user_id") > 0)
        .select("feed_id", "user_id", "timestamp", "user_embedding", *(pl.col(key).list.head(LIMIT + 1) for key in HISTORY))
        .sort(pl.col("feed_id").hash(seed=SEED), "feed_id").head(1024).collect() for path in files
    ]).sort("timestamp", "feed_id").unique("user_id", keep="first", maintain_order=True)
    return frame.filter(pl.col(HISTORY[0]).list.len() > FIRST_ANCHOR + RECENT + 1)


def matched_pairs(raw, vectors):
    groups = defaultdict(list)
    occurrences = []
    for row in raw.iter_rows(named=True):
        event, index, category = (row[key][0] for key in HISTORY)
        if event <= 0 or index < 0 or event in row[HISTORY[0]][1:]:
            continue
        groups[(row["timestamp"] // 86400, category)].append(len(occurrences))
        occurrences.append((row, event, index, category))
    item_ids = np.array([row[1] for row in occurrences])
    item_idx = np.array([row[2] for row in occurrences])
    embeddings = item_vectors(item_idx, item_ids, vectors)
    pairs = []
    differences = []
    for candidates in groups.values():
        pool = np.asarray(candidates, dtype=np.int64)
        for query in pool:
            row, event, index, category = occurrences[query]
            hist_ids = np.asarray(row[HISTORY[0]][1:])
            history = item_vectors(row[HISTORY[1]][1:], hist_ids, vectors)
            if not history[:RECENT].any(axis=1).all() or not embeddings[query].any():
                continue
            anchors, _ = contexts(history, hist_ids, row["feed_id"])
            if not (np.asarray(row[HISTORY[2]][1:])[anchors] == category).any():
                continue
            available = pool[(item_ids[pool] != event) & ~np.isin(item_ids[pool], hist_ids) & (pool != query)]
            if not len(available):
                continue
            rng = np.random.default_rng(int(row["feed_id"]) ^ SEED)
            candidates = rng.choice(available, min(48, len(available)), replace=False)
            proposed = np.r_[query, candidates]
            context = unit(history[:RECENT].sum(axis=0))
            near = embeddings[proposed] @ context
            maximum = (embeddings[proposed] @ history[history.any(axis=1)].T).max(axis=1)
            gaps = np.abs(np.column_stack((near[1:] - near[0], maximum[1:] - maximum[0])))
            eligible = (gaps[:, 0] <= 0.12) & (gaps[:, 1] <= 0.10) & embeddings[candidates].any(axis=1)
            if not eligible.any():
                continue
            donor = int(np.argmin(np.where(eligible, gaps.sum(axis=1), np.inf)))
            negative = candidates[donor]
            differences.append(gaps[donor])
            pairs.append({"feed_id": row["feed_id"], "timestamp": row["timestamp"], "user_id": row["user_id"],
                          "user_embedding": row["user_embedding"], "item_id": [event, int(item_ids[negative])],
                          "item_id__embedding_idx": [index, int(item_idx[negative])], "category_id": [category, category],
                          "target": [1, 0], **{key: row[key][1:] for key in HISTORY},
                          **{field: [0., 0.] for field in NUMERIC}})
    table = pl.DataFrame(pairs)
    fitting = table["timestamp"].to_numpy() < CUT
    train_items = table.filter(fitting)["item_id"].explode().unique().to_numpy()
    held_items = table["item_id"].to_numpy()
    disjoint = np.asarray([not np.isin(ids, train_items).any() for ids in held_items], dtype=bool)
    keep = fitting | disjoint
    return table.filter(keep), {"raw_sample_histories": len(raw), "matched_pairs_before_id_check": len(table),
                                "held_pairs_dropped_for_shared_item_id": int((~keep).sum()),
                                "median_absolute_cosine_gaps": np.median(np.asarray(differences)[keep], axis=0).tolist()}


def run():
    vectors = load_vectors(TRAIN)
    pairs, provenance = matched_pairs(samples(), vectors)
    source, shared, context, _ = history_features(pairs, vectors)
    fit = source["timestamp"].to_numpy() < CUT
    train, starts, counts = np.unique(source["feed_id"].to_numpy()[fit], return_index=True, return_counts=True)
    held = source.filter(~fit)
    users = held["user_id"].to_numpy()[::2]
    if (not (counts == 2).all() or len(np.unique(users)) != len(held) // 2
            or len(np.intersect1d(users, source.filter(fit)["user_id"].to_numpy()))):
        raise ValueError("Unexpected paired chronology or user overlap")
    positive = held["target"].to_numpy().reshape(-1, 2)[:, 0] == 1
    base = np.column_stack((shared[:, 1:], context[:, 0]))
    losses = {}
    accuracy = {}
    for j, name in enumerate(ARMS):
        x = base if j == 0 else np.column_stack((base, context[:, j]))
        x = x / x[fit].std(axis=0).clip(min=0.025)
        weight = fit_logit(x[fit], starts, counts, source["target"].to_numpy()[fit])
        logits = (x[~fit] @ weight).reshape(-1, 2)
        margin = (logits[:, 0] - logits[:, 1]) * np.where(positive, 1, -1)
        losses[name] = np.logaddexp(0, -margin)
        accuracy[name] = float(((margin > 0) + 0.5 * (margin == 0)).mean())
    comparisons = {}
    for control in ("unordered", "shuffled"):
        effect = paired_bootstrap(losses["ordered"] - losses[control], users)
        comparisons[f"ordered_vs_{control}"] = {"delta_logloss": effect["delta_ndcg"], "ci95": effect["ci95"]}
    return {**provenance, "fit_pairs": len(train), "held_pairs": len(users),
            "held_logloss": {arm: float(loss.mean()) for arm, loss in losses.items()},
            "held_accuracy": accuracy, "comparisons": comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n")
