"""Past-only history recovery and a zero-initialized status-token ablation."""

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.utils.data import Dataset

from neural_model import HistoryRanker


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def history_rows(root, limit):
    columns = ["feed_id", "timestamp", "history__item_id", "history__item_id__embedding_idx"]
    frame = pl.read_parquet(sorted((Path(root) / "impressions").glob("*.parquet")), columns=columns)
    return frame.sort("timestamp", "feed_id").with_columns(pl.col(columns[2:]).list.head(limit))


def build_lookup(train_root, target_roots, history_limit, output, expected_parts=512):
    """Query only past train metadata for missing IDs; never read target labels."""
    train_root, output = Path(train_root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    needed, cutoff = [], None
    for root in target_roots:
        frame = history_rows(root, history_limit)
        minimum = int(frame["timestamp"].min())
        cutoff = minimum if cutoff is None else min(cutoff, minimum)
        needed.append(frame.select("history__item_id", "history__item_id__embedding_idx")
                      .explode("history__item_id", "history__item_id__embedding_idx")
                      .filter((pl.col("history__item_id") > 0) & (pl.col("history__item_id__embedding_idx") == -1))
                      .select(pl.col("history__item_id").alias("item_id")))
    wanted = pl.concat(needed).unique()
    parts = sorted((train_root / "impressions").glob("*.parquet"))
    if len(parts) != expected_parts:
        raise ValueError(f"Recovery requires {expected_parts} train shards, found {len(parts)}")
    matches, provenance = [], []
    for number, path in enumerate(parts, 1):
        source = pl.read_parquet(path, columns=["timestamp", "item_id", "item_id__embedding_idx",
                                              "history__item_id", "history__item_id__embedding_idx"])
        timestamp = int(source["timestamp"].max())
        if timestamp >= cutoff:
            raise ValueError("Recovery source is not strictly earlier than every target split")
        provenance.append({"name": path.name, "bytes": path.stat().st_size,
                           "max_timestamp": timestamp, "feeds": len(source)})
        for prefix in ("", "history__"):
            item, index = prefix + "item_id", prefix + "item_id__embedding_idx"
            matched = (source.select(item, index).explode(item, index)
                       .select(pl.col(item).alias("item_id"), pl.col(index).alias("train_index"))
                       .filter((pl.col("item_id") > 0) & (pl.col("train_index") >= 0))
                       .join(wanted, on="item_id", how="semi")
                       .group_by("item_id").agg(pl.col("train_index").min().alias("minimum"),
                                                pl.col("train_index").max().alias("maximum")))
            matches.append(matched)
        if number % 32 == 0 or number == len(parts):
            print(json.dumps({"recovery_lookup_parts": number, "total": len(parts)}), flush=True)
    mapping = pl.concat(matches).group_by("item_id").agg(pl.col("minimum").min(), pl.col("maximum").max())
    conflicts = int((mapping["minimum"] != mapping["maximum"]).sum())
    mapping = mapping.filter(pl.col("minimum") == pl.col("maximum")).sort("item_id")
    meta = json.loads((train_root / "item_embeddings/data.meta").read_text())
    table = np.memmap(train_root / "item_embeddings/data.memmap", mode="r", dtype=meta["dtype"],
                      shape=tuple(meta["shape"]), order=meta.get("order", "C"))
    indices = mapping["minimum"].to_numpy().astype(np.int64)
    if len(indices) and (indices.min() < 0 or indices.max() >= len(table)):
        raise ValueError("Invalid recovery embedding index")
    vectors = np.array(table[indices], copy=True)
    nonzero = np.any(vectors != 0, axis=1)
    item_ids = mapping["item_id"].to_numpy()[nonzero]
    lookup = {"item_ids": item_ids, "train_indices": indices[nonzero], "vectors": vectors[nonzero]}
    path = output / "recovery_lookup.npz"
    np.savez_compressed(path, **lookup)
    prepared = train_root.parent / "preparation.json"
    report = {"requested_missing_ids": len(wanted), "mapped_ids": len(item_ids),
              "excluded_conflicting_ids": conflicts, "excluded_zero_vectors": int((~nonzero).sum()),
              "train_max_timestamp": max(part["max_timestamp"] for part in provenance),
              "target_min_timestamp": cutoff, "parts": provenance, "expected_parts": expected_parts,
              "target_labels_or_positions_read": False, "future_vectors_used": False,
              "train_preparation_sha256": sha256(prepared) if prepared.exists() else None,
              "lookup_sha256": sha256(path)}
    (output / "recovery_lookup.json").write_text(json.dumps(report, indent=2) + "\n")
    return lookup, report


class HistoryOverlay(Dataset):
    """Overlay histories without modifying shared raw tensors or numeric features."""

    def __init__(self, base, raw_root, lookup, recover):
        self.base, self.lookup, self.recover = base, lookup, recover
        raw = history_rows(raw_root, base.history_limit)
        if not raw["feed_id"].equals(base.feeds["feed_id"]):
            raise ValueError("History rows and base feed order differ")
        names = ["history__item_id", "history__item_id__embedding_idx"]
        raw = raw.filter(pl.col(names[0]).list.len() > 0).select(names).explode(names)
        ids, indices = raw[names[0]].to_numpy(), raw[names[1]].to_numpy()
        if len(raw) != len(base.history_items) or np.any(indices < -1):
            raise ValueError("History alignment or missing-index convention differs")
        self.status = torch.from_numpy(np.where(indices >= 0, 0, 1).astype(np.int64))
        self.recovered_index = np.full(len(raw), -1, dtype=np.int64)
        if len(lookup["item_ids"]):
            location = np.searchsorted(lookup["item_ids"], ids)
            safe = np.minimum(location, len(lookup["item_ids"]) - 1)
            eligible = (indices == -1) & (ids > 0) & (location < len(lookup["item_ids"]))
            eligible &= lookup["item_ids"][safe] == ids
            self.recovered_index[eligible] = location[eligible]
            if recover:
                self.status[eligible] = 2
        self.coverage = {"history_events": len(raw), "original_missing_events": int((indices == -1).sum()),
                         "recoverable_events": int((self.recovered_index >= 0).sum()), "recovery_enabled": recover}

    def __getattr__(self, name):
        return getattr(self.base, name)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        if index < 0:
            index += len(self.base)
        row = self.base[index]
        start, end = self.base.history_offsets[index:index + 2]
        matches = self.recovered_index[start:end]
        present = matches >= 0
        if self.recover and present.any():
            values = row["history_embeddings"].clone()
            values[present] = torch.as_tensor(self.lookup["vectors"][matches[present]], dtype=values.dtype)
            row["history_embeddings"] = values
        row["history_status"] = self.status[start:end]
        row["_feed_id"] = torch.tensor([int(self.base.feeds["feed_id"][index])], dtype=torch.int64)
        return row


class StatusHistoryRanker(HistoryRanker):
    """Add only missing/recovered offsets before the existing input LayerNorm."""

    def __init__(self, **params):
        super().__init__(**params)
        self.history_status = nn.Embedding(3, self.item.out_features, padding_idx=0,
                                           _weight=torch.zeros(3, self.item.out_features))

    def load_initial(self, state):
        result = self.load_state_dict(state, strict=False)
        if result.missing_keys != ["history_status.weight"] or result.unexpected_keys:
            raise ValueError(f"Unexpected pretrained parameter mismatch: {result}")

    def forward(self, batch):
        def add_status(module, inputs):
            tokens, = inputs
            status = batch["history_status"]
            if tokens.shape[1] != 1 + status.shape[1] + batch["candidate_padding"].shape[1]:
                raise ValueError("Base token layout changed")
            offset = self.history_status(status).masked_fill(batch["history_padding"][..., None], 0)
            zero_prefix = torch.zeros_like(tokens[:, :1])
            zero_candidates = torch.zeros_like(tokens[:, 1 + status.shape[1]:])
            return (tokens + torch.cat((zero_prefix, offset, zero_candidates), dim=1),)
        hook = self.input_norm.register_forward_pre_hook(add_status)
        try:
            return super().forward(batch)
        finally:
            hook.remove()
