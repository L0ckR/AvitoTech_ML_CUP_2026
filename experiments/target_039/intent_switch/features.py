"""Apply production history transition estimates to pre-impression validation inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.intent_switch.teacher import CACHE, WINDOW, encode_nodes, load_teachers, score_history
from experiments.target_039.retrieval.measure import VAL, load_vectors

HERE = Path(__file__).resolve().parent
DEFAULT = Path("/tmp/avito-intent-switch/features.parquet")
HALF_LIFE = 8
ID, IX, CATEGORY = "item_id", "item_id__embedding_idx", "category_id"


def flattened(frame, prefix, table, centers):
    sizes = frame[prefix + ID].list.len().to_numpy()
    boundaries = np.r_[0, np.cumsum(sizes, dtype=np.int64)]
    columns = []
    for name in (ID, IX, CATEGORY):
        series = frame[prefix + name]
        if not np.array_equal(sizes, series.list.len().to_numpy()):
            raise ValueError("Misaligned impression arrays")
        columns.append(series.explode(empty_as_null=False).to_numpy())
    items, indices, categories = columns
    if (indices >= len(table)).any() or (indices < -1).any():
        raise ValueError("Invalid split-local embedding index")
    nodes = np.full(len(items), -1, dtype=np.int32)
    valid = np.flatnonzero((indices >= 0) & (items > 0))
    for start in range(0, len(valid), 8192):
        rows = valid[start:start+8192]
        nodes[rows] = encode_nodes(categories[rows], table[indices[rows]], centers)
    return boundaries, items, nodes


def score_slate(history_items, history_nodes, candidate_nodes, forward, reverse):
    valid = history_nodes >= 0
    items = history_items[valid]
    history = history_nodes[valid]
    if len(items):
        history = history[np.r_[True, items[1:] != items[:-1]]]
    available = (candidate_nodes >= 0) & bool(len(history))
    values = np.zeros((len(candidate_nodes), 6), dtype=np.float32)
    last_same = np.zeros(len(candidate_nodes), dtype=bool)
    if available.any():
        candidates = candidate_nodes[available]
        node_ids, inverse = np.unique(candidates, return_inverse=True)
        node_values = np.empty((len(node_ids), values.shape[1]), dtype=np.float32)
        node_values[:, :2] = score_history(history, node_ids, forward)
        node_values[:, 2:4] = score_history(history, node_ids, reverse)
        decay = np.exp2(-np.arange(len(history)) / HALF_LIFE)
        recent = np.bincount(history, weights=decay, minlength=len(forward.logprior))
        node_values[:, 4] = recent[node_ids] / decay.sum()
        node_values[:, 5] = forward.logprior[node_ids]
        values[available] = node_values[inverse]
        last_same[available] = candidates == history[0]
    if not np.isfinite(values).all() or np.any(values[last_same][:, [1, 3]] != 0):
        raise ValueError("Invalid switch or log-probability output")
    return available, last_same, values


def materialize(output):
    centers, forward, reverse = load_teachers()
    np.testing.assert_array_equal(forward.logprior, reverse.logprior)
    vectors = load_vectors(VAL)
    shards = sorted((VAL / "impressions").glob("*.parquet"))
    collect = []
    for path in shards:
        frame = pl.scan_parquet(path).select(
            "feed_id", ID, IX, CATEGORY,
            *[pl.col("history__" + name).list.head(WINDOW) for name in (ID, IX, CATEGORY)]
        ).collect()
        cp, item_ids, nodes = flattened(frame, "", vectors, centers)
        hp, hist_ids, hist_nodes = flattened(frame, "history__", vectors, centers)
        available = np.empty(len(item_ids), dtype=bool)
        last = np.empty(len(item_ids), dtype=bool)
        values = np.empty((len(item_ids), 6), dtype=np.float32)
        for i in range(len(frame)):
            cand = slice(cp[i], cp[i+1])
            hist = slice(hp[i], hp[i+1])
            available[cand], last[cand], values[cand] = score_slate(
                hist_ids[hist], hist_nodes[hist], nodes[cand], forward, reverse
            )
        fields = ["true_next", "true_switch", "reverse_next", "reverse_switch", "recent_share", "node_logprior"]
        collect.append(pl.DataFrame({
            "feed_id": np.repeat(frame["feed_id"].to_numpy(), np.diff(cp)).astype(np.int64),
            "item_id": item_ids.astype(np.int64), "available": available,
            **{k: values[:, i] for i, k in enumerate(fields)}, "last_same": last,
        }))
    result = pl.concat(collect).sort("feed_id", "item_id")
    if result.height != 1389971 or result["feed_id"].n_unique() != 14423:
        raise ValueError("Incomplete randomized release")
    if result.select(pl.struct("feed_id", "item_id").n_unique()).item() != len(result):
        raise ValueError("Duplicate candidate keys")
    output.parent.mkdir(exist_ok=True, parents=True)
    tmp = output.with_suffix(".partial")
    result.write_parquet(tmp, compression="zstd")
    tmp.replace(output)
    report = {
        "file_sha256": digest(output), "teacher_sha256": digest(CACHE),
        "sources": {"split": str(VAL), "impression_shards": len(shards),
                    "columns": ["feed_id", ID, IX, CATEGORY, *["history__" + k for k in (ID, IX, CATEGORY)]]},
        "feed_count": result["feed_id"].n_unique(), "candidate_count": len(result),
        "available_rows": int(result["available"].sum()), "last_same_rows": int(result["last_same"].sum()),
        "history_max_raw_events": WINDOW, "history_recent_share_halflife": HALF_LIFE,
    }
    (HERE / "features.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=DEFAULT, type=Path)
    materialize(parser.parse_args().output)
