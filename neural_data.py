"""Whole-feed tensors for the official Avito archive, with optional ranker features."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from item_priors import add_item_priors


KEYS = ["feed_id", "item_id"]
FLOATS = [f"f{i}" for i in range(1, 6)]
HISTORY = ["item_id__embedding_idx", "category_id", "event_type", "event_source"]
EXCLUDED = {*KEYS, "target", "pos", "timestamp", "user_id"}


def _read_features(source):
    if isinstance(source, pl.DataFrame):
        return source
    source = Path(source)
    return pl.read_parquet(sorted(source.glob("*.parquet")) if source.is_dir() else source)


class FeedData(Dataset):
    """Keep embeddings as int8 in RAM and cast only the selected batch to float32.

    ``feeds`` is chronological metadata; ``keys`` and ``targets`` follow candidate
    order within each feed. A torch Subset selects complete feeds without leakage.
    The numeric normalizer must be fitted on training feed indices only.
    """

    def __init__(self, root, history_limit=64, features=None, feature_names=None,
                 prior_table=None, limit=0, files=None):
        root = Path(root)
        if history_limit < 0:
            raise ValueError("history_limit must be nonnegative")
        self.history_limit = history_limit
        impressions = root / "impressions" if (root / "impressions").is_dir() else root
        files = sorted(map(Path, files)) if files is not None else sorted(impressions.glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"No impression shards in {impressions}")
        raw = pl.scan_parquet(files).sort("timestamp", "feed_id")
        if limit:
            raw = raw.head(limit)
        raw = raw.collect()
        self.feeds = raw.select("feed_id", "timestamp", "user_id")
        if self.feeds["feed_id"].n_unique() != len(raw):
            raise ValueError("Duplicate feed IDs in input")
        counts = raw["item_id"].list.len().to_numpy()
        self.offsets = np.r_[0, counts.cumsum(dtype=np.int64)]
        columns = ["item_id", "category_id", *FLOATS, "item_id__embedding_idx"]
        columns.extend(name for name in ("target", "pos") if name in raw.columns)
        flat = raw.select("feed_id", *columns).explode(columns)
        self.keys = flat.select(KEYS)
        # Production may show the same item more than once in a feed. Original
        # position identifies the occurrence; it remains excluded from inputs.
        alignment_keys = [*KEYS, "pos"] if "pos" in flat else KEYS
        if "pos" in flat and (flat["pos"].null_count() or (flat["pos"] < 0).any()):
            raise ValueError("Production positions must be present and nonnegative")
        self.targets = torch.from_numpy(flat["target"].to_numpy().astype(np.float32)) if "target" in flat else None
        self.positions = torch.from_numpy(flat["pos"].to_numpy().astype(np.int64)) if "pos" in flat else None
        self.category = torch.from_numpy(flat["category_id"].to_numpy().astype(np.int64))
        self.users = torch.tensor(raw["user_embedding"].to_list(), dtype=torch.float32)

        embedding_root = root / "item_embeddings" if (root / "item_embeddings").is_dir() else root
        meta = json.loads((embedding_root / "data.meta").read_text())
        embeddings = np.memmap(embedding_root / "data.memmap", mode="r", dtype=meta["dtype"],
                               shape=tuple(meta["shape"]), order=meta.get("order", "C"))

        def lookup(indices):
            indices = indices.to_numpy().astype(np.int64)
            if np.any(indices < -1) or np.any(indices >= len(embeddings)):
                raise ValueError("Embedding index outside this split's table")
            values = np.array(embeddings[np.maximum(indices, 0)], copy=True)
            values[indices < 0] = 0
            return torch.from_numpy(values)

        self.items = lookup(flat["item_id__embedding_idx"])
        history_columns = [f"history__{name}" for name in HISTORY]
        history = raw.select(pl.col(name).list.head(history_limit) for name in history_columns)
        self.history_offsets = np.r_[0, history[history_columns[0]].list.len().to_numpy().cumsum(dtype=np.int64)]
        history = history.filter(pl.col(history_columns[0]).list.len() > 0).explode(history_columns)
        self.history_items = lookup(history[history_columns[0]])
        self.history_codes = {
            name: torch.from_numpy(history[column].to_numpy().astype(np.int64))
            for name, column in zip(("category", "type", "source"), history_columns[1:])
        }
        for codes in (self.category, *self.history_codes.values()):
            if codes.numel() and (codes.min() < 0 or codes.max() >= 128):
                raise ValueError("Expected anonymized nonnegative int8 categorical codes")
        del embeddings, history, raw

        numeric = flat.select(*alignment_keys, *FLOATS).with_columns(
            (flat["item_id__embedding_idx"] < 0).cast(pl.Float32).alias("embedding_missing")
        ) if features is None else _read_features(features)
        if "pos" in flat and "pos" not in numeric:
            raise ValueError("Production prepared features must preserve original pos for occurrence alignment")
        if prior_table is not None:
            numeric = add_item_priors(numeric, _read_features(prior_table))
        self.feature_names = feature_names or [name for name in numeric.columns if name not in EXCLUDED]
        if not self.feature_names or set(self.feature_names) & EXCLUDED:
            raise ValueError("Invalid model feature names")
        numeric = flat.select(alignment_keys).join(
            numeric.select(*alignment_keys, *self.feature_names).with_columns(pl.lit(True).alias("_found")),
            on=alignment_keys, how="left", validate="1:1", maintain_order="left")
        if numeric["_found"].null_count():
            raise ValueError("Prepared features do not cover all candidate keys")
        values = numeric.select(self.feature_names).to_numpy().astype(np.float32)
        self.features = torch.from_numpy(np.nan_to_num(values, nan=0, posinf=0, neginf=0))
        self.normalization = None

    def fit_normalization(self, feed_indices):
        """Fit candidate feature mean/std on explicitly selected training feeds."""
        selected = np.zeros(len(self), dtype=bool)
        selected[np.asarray(feed_indices, dtype=np.int64)] = True
        rows = np.repeat(selected, np.diff(self.offsets))
        if not rows.any():
            raise ValueError("Cannot fit normalization without training candidates")
        values = self.features.numpy()[rows]
        mean = values.mean(axis=0, dtype=np.float64)
        scale = values.std(axis=0, dtype=np.float64)
        state = {"features": self.feature_names, "mean": mean.tolist(), "scale": np.maximum(scale, 1e-6).tolist()}
        self.set_normalization(state)
        return state

    def set_normalization(self, state):
        if state["features"] != self.feature_names:
            raise ValueError("Numeric feature order differs from training")
        self.normalization = (torch.tensor(state["mean"], dtype=torch.float32),
                              torch.tensor(state["scale"], dtype=torch.float32))

    def __len__(self):
        return len(self.feeds)

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        rows = slice(self.offsets[index], self.offsets[index + 1])
        history = slice(self.history_offsets[index], self.history_offsets[index + 1])
        numeric = self.features[rows]
        if self.normalization is not None:
            mean, scale = self.normalization
            numeric = ((numeric - mean) / scale).clamp(-10, 10)
        result = {
            "candidate_embeddings": self.items[rows].float(),
            "candidate_features": numeric,
            "candidate_category": self.category[rows],
            "user_embedding": self.users[index],
            "history_embeddings": self.history_items[history].float(),
            **{f"history_{name}": values[history] for name, values in self.history_codes.items()},
        }
        if self.targets is not None:
            result["target"] = self.targets[rows]
        if self.positions is not None:
            result["position"] = self.positions[rows]
        return result


def collate_feeds(feeds):
    """Pad complete candidate lists and histories independently; True means pad."""
    batch = {name: torch.stack([feed[name] for feed in feeds]) if name == "user_embedding"
             else pad_sequence([feed[name] for feed in feeds], batch_first=True)
             for name in feeds[0]}
    for prefix in ("candidate", "history"):
        lengths = torch.tensor([len(feed[f"{prefix}_embeddings"]) for feed in feeds])
        batch[f"{prefix}_padding"] = torch.arange(lengths.max())[None, :] >= lengths[:, None]
    return batch
