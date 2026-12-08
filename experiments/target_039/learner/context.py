"""Dense history and within-slate neighborhood features for the OOF reranker."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path("/tmp/avito-ml-cup-2026/neural-raw")
VAL = Path("/tmp/avito-model-plan/real_val")
HISTORY_WINDOWS = (8, 32, 128, 256)
COLS = (
    "feed_id",
    "item_id",
    "category_id",
    "item_id__embedding_idx",
    "user_embedding",
    "history__category_id",
    "history__event_type",
    "history__event_source",
    "history__item_id__embedding_idx",
)


def vectors(raw):
    container = raw / "item_embeddings"
    if not container.is_dir():
        container = raw
    metadata = json.loads((container / "data.meta").read_text())
    return np.memmap(
        container / "data.memmap",
        mode="r",
        dtype=metadata["dtype"],
        shape=tuple(metadata["shape"]),
    )


def normalize(matrix):
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return (matrix / norms.clip(min=1e-8)).astype(np.float32), norms.squeeze(-1)


def retrieve(matrix, indices):
    indices = np.asarray(indices, dtype=np.intp)
    if (indices < -1).any() or (indices >= len(matrix)).any():
        raise ValueError("Invalid embedding index")
    values = np.zeros((len(indices), matrix.shape[1]), dtype=np.float32)
    valid = indices >= 0
    values[valid] = matrix[indices[valid]]
    return normalize(values)


def masked_stats(similarity, mask):
    count = np.broadcast_to(mask, similarity.shape).sum(axis=1)
    return (
        np.where(mask, similarity, -1).max(axis=1, initial=-1),
        (similarity * mask).sum(axis=1) / count.clip(min=1),
        count,
    )


def add_pool(features, label, similarity, mask):
    maximum, mean, count = masked_stats(similarity, mask)
    features[f"{label}_max"] = maximum
    features[f"{label}_mean"] = mean
    features[f"{label}_count"] = count


def feed_features(row, matrix):
    ids = np.asarray(row["item_id"], dtype=np.int32)
    categories = np.asarray(row["category_id"], dtype=np.int16)
    items, item_norms = retrieve(matrix, row["item_id__embedding_idx"])
    history, history_norms = retrieve(matrix, row["history__item_id__embedding_idx"])
    h_category = np.asarray(row["history__category_id"], dtype=np.int16)
    h_event = np.asarray(row["history__event_type"], dtype=np.int16)
    h_source = np.asarray(row["history__event_source"], dtype=np.int16)
    user, user_norm = normalize(np.asarray(row["user_embedding"], dtype=np.float32))
    if len(ids) != len(categories) or len(h_category) != len(history) or not len(ids):
        raise ValueError(f"Unaligned candidate/history arrays in feed {row['feed_id']}")
    history_valid = history_norms > 0
    item_valid = item_norms > 0
    item_mask = item_valid[:, None]
    valid = item_mask & history_valid[None, :]
    same = (categories[:, None] == h_category[None, :]) & (categories[:, None] > 0)
    distances = items @ history.T
    positions = np.arange(len(history))
    output = {
        "feed_id": np.full(len(ids), row["feed_id"], dtype=np.int32),
        "item_id": ids,
        "item_norm": item_norms,
        "user_norm": np.full(len(ids), user_norm),
        "history_length": np.full(len(ids), len(history)),
        "history_vector_count": np.full(len(ids), history_valid.sum()),
    }
    for length in HISTORY_WINDOWS:
        window = valid & (positions < length)
        add_pool(output, f"history_{length}", distances, window)
        add_pool(output, f"same_category_{length}", distances, window & same)
    if len(history):
        nearest = np.where(valid, distances, -1).argmax(axis=1)
        output["nearest_history_position"] = np.where(
            item_valid & history_valid.any(), nearest, -1
        )
        output["nearest_history_event"] = np.where(
            item_valid & history_valid.any(), h_event[nearest], -1
        )
        output["nearest_history_source"] = np.where(
            item_valid & history_valid.any(), h_source[nearest], -1
        )
    else:
        for name in ("position", "event", "source"):
            output[f"nearest_history_{name}"] = np.full(len(ids), -1)
    for event in (1, 2, 3, 4, 5):
        add_pool(
            output,
            f"event_{event}",
            distances,
            valid & (h_event == event) & (positions < 128),
        )
    for half_life in (4, 16, 64):
        weights = np.exp2(-positions / half_life) * history_valid
        profile, _ = normalize(weights @ history)
        output[f"history_ema_{half_life}"] = items @ profile
        output[f"user_history_alignment_{half_life}"] = np.full(
            len(ids), user @ profile
        )
        same_weights = same * weights
        category_profile, _ = normalize((same_weights @ history).astype(np.float32))
        output[f"same_category_ema_{half_life}"] = (items * category_profile).sum(
            axis=1
        )
    slate_sim = items @ items.T
    neighbors = (item_mask & item_valid[None, :]) & ~np.eye(len(ids), dtype=bool)
    same_category = (categories[:, None] == categories[None, :]) & (
        categories[:, None] > 0
    )
    add_pool(output, "slate_all", slate_sim, neighbors)
    add_pool(output, "slate_same_category", slate_sim, neighbors & same_category)
    for edge in (0.7, 0.85, 0.95):
        output[f"slate_cos_support_{int(edge * 100)}"] = (
            neighbors & (slate_sim >= edge)
        ).sum(axis=1)
    max_neighbor = np.where(neighbors, slate_sim, -1).argmax(axis=1)
    output["best_neighbor_user_cos_gap"] = np.where(
        neighbors.any(axis=1),
        (items - items[max_neighbor]) @ user,
        0,
    )
    output["category_frac_delta_history_32"] = (
        same_category.sum(axis=1) / len(ids)
    ) - (same[:, :32].sum(axis=1) / max(1, min(32, len(history))))
    return {
        key: values.astype(np.float32) if key not in ("feed_id", "item_id") else values
        for key, values in output.items()
    }


def build(raw, output):
    matrix = vectors(raw)
    shards = sorted((raw / "impressions").glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(raw / "impressions")
    output.mkdir(parents=True, exist_ok=True)
    for index, shard in enumerate(shards, 1):
        saved = output / shard.name
        if saved.exists():
            continue
        feeds = pl.read_parquet(shard, columns=COLS)
        prepared = [feed_features(row, matrix) for row in feeds.iter_rows(named=True)]
        durable = pl.DataFrame(
            {
                key: np.concatenate([feed[key] for feed in prepared])
                for key in prepared[0]
            }
        )
        temporary = saved.with_suffix(".tmp")
        durable.write_parquet(temporary, compression="zstd")
        temporary.replace(saved)
        if index % 16 == 0 or index == len(shards):
            print(
                json.dumps(
                    {"shards": index, "total": len(shards), "path": str(output)}
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(VAL if args.split == "val" else ROOT / "test", args.output)
