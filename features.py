"""Build candidate features from complete feeds in one impressions shard."""

from pathlib import Path

import numpy as np
import polars as pl

NUMERIC = ["f1", "f2", "f3", "f4", "f5"]
RELATIVE = [*NUMERIC, "embedding_dot", "embedding_cosine"]
CANDIDATE_COLUMNS = ["item_id", "category_id", *NUMERIC, "item_id__embedding_idx"]
HISTORY_COLUMNS = ["history__item_id", "history__category_id", "history__item_id__embedding_idx"]


def _unit_vectors(vectors, norms):
    return vectors / np.where(norms > 0, norms, 1)[..., None]


def _history_features(row, items, embeddings):
    features = {}
    for name in ("item_id", "category_id"):
        candidates = np.asarray(row[name])
        history = np.asarray(row[f"history__{name}"])
        matches = (candidates[:, None] == history) & (candidates[:, None] != 0)
        recency = 1 / np.arange(1, len(history) + 1, dtype=np.float32)
        features[f"history_{name}_count"] = matches.sum(axis=1)
        features[f"history_{name}_recency"] = (matches * recency).max(axis=1, initial=0)

    indices = np.asarray(row["history__item_id__embedding_idx"][:32], dtype=np.intp)
    recent = embeddings[indices[indices >= 0]].astype(np.float32)
    norms = np.linalg.norm(recent, axis=1)
    present = norms > 0
    if present.any():
        similarities = np.einsum("ij,kj->ik", items, _unit_vectors(recent[present], norms[present]))
        features["history_cosine_max"] = similarities.max(axis=1)
        features["history_cosine_mean"] = similarities.mean(axis=1)
    else:
        features["history_cosine_max"] = np.zeros(len(items), dtype=np.float32)
        features["history_cosine_mean"] = np.zeros(len(items), dtype=np.float32)
    return features


def _embedding_features(batch, embeddings, schema, history):
    features = {name: [] for name in schema}
    for row in batch:
        user = np.asarray(row["user_embedding"], dtype=np.float32)
        indices = np.asarray(row["item_id__embedding_idx"], dtype=np.intp)
        present = indices >= 0
        items = np.zeros((len(indices), embeddings.shape[1]), dtype=np.float32)
        items[present] = embeddings[indices[present]]
        unit_items = _unit_vectors(items, np.linalg.norm(items, axis=1))
        values = {
            "embedding_dot": items @ user,
            "embedding_cosine": unit_items @ _unit_vectors(user, np.linalg.norm(user)),
            "embedding_missing": ~present,
        }
        if history:
            values.update(_history_features(row, unit_items, embeddings))
        for name, values_in_feed in values.items():
            features[name].append(values_in_feed)
    return pl.DataFrame(features, schema=schema).to_struct()


def candidate_features(source: Path, embeddings: np.ndarray, *, history: bool = True) -> pl.DataFrame:
    """Return one row per candidate, with each feed contiguous and sorted by ID."""
    feeds = pl.scan_parquet(source)
    available = feeds.collect_schema()
    metadata = [name for name in ("timestamp", "user_id") if name in available]
    arrays = CANDIDATE_COLUMNS + [name for name in ("target", "pos") if name in available]
    feature_names = ["embedding_dot", "embedding_cosine", "embedding_missing"]
    inputs = ["user_embedding", "item_id__embedding_idx"]
    if history:
        feature_names.extend(
            f"history_{name}_{stat}" for name in ("item_id", "category_id") for stat in ("count", "recency")
        )
        feature_names.extend(("history_cosine_max", "history_cosine_mean"))
        inputs.extend(("item_id", "category_id", *HISTORY_COLUMNS))
    schema = {name: pl.List(pl.Float32) for name in feature_names}

    return (
        feeds.select("feed_id", *metadata, "user_embedding", *arrays, *(HISTORY_COLUMNS if history else []))
        .sort("feed_id")
        .with_columns(
            pl.struct(inputs)
            .map_batches(
                lambda batch: _embedding_features(batch, embeddings, schema, history),
                return_dtype=pl.Struct(schema),
                is_elementwise=True,
            )
            .alias("embeddings")
        )
        .unnest("embeddings")
        .select("feed_id", *metadata, *arrays, *feature_names)
        .explode([*arrays, *feature_names])
        .drop("item_id__embedding_idx")
        .with_columns(pl.col(NUMERIC).fill_nan(None), pl.col("category_id").fill_null(0))
        .with_columns(
            pl.len().over("feed_id").alias("feed_size"),
            pl.len().over("feed_id", "category_id").alias("feed_category_count"),
            *[
                expr.cast(pl.Float32).alias(f"{name}_feed_{stat}")
                for name in RELATIVE
                for stat, expr in (
                    ("rank", pl.col(name).rank("average").over("feed_id") / pl.col(name).count().over("feed_id")),
                    ("diff", pl.col(name) - pl.col(name).mean().over("feed_id")),
                )
            ],
        )
        .collect(engine="streaming")
    )
