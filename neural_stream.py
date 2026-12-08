"""Pretrain on all production shards while keeping one shard of tensors in RAM."""

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader

from features import candidate_features
from neural_data import FeedData, collate_feeds


class ProductionStream:
    def __init__(self, root, *, history_limit, feature_names, normalization,
                 before_timestamp, batch_size, seed, features=None, feature_cache=None,
                 prior_table=None, prior_map=None, pin_memory=False):
        self.root = Path(root)
        self.parts = sorted((self.root / "impressions").glob("*.parquet"))
        if not self.parts:
            raise ValueError("No production shards found")
        self.history_limit, self.feature_names = history_limit, feature_names
        self.normalization = normalization
        self.batch_size, self.seed, self.pin_memory = batch_size, seed, pin_memory
        self.features = Path(features) if features else None
        if self.features and not self.features.is_dir():
            raise ValueError("Streaming prepared features must be a directory of matching shards")
        self.prior_table, self.overrides = prior_table, {}
        self.prior_map_sha256 = None
        if prior_map:
            prior_map = Path(prior_map)
            config = json.loads(prior_map.read_text())
            self.prior_map_sha256 = hashlib.sha256(prior_map.read_bytes()).hexdigest()
            self.prior_table = prior_map.parent / config["default"]
            self.overrides = {name: prior_map.parent / path for name, path in config["overrides"].items()}
            if set(self.overrides) != set(config["source_parts"]):
                raise ValueError("Every source shard must have exactly one out-of-shard prior table")
            if set(self.overrides) - {p.name for p in self.parts}:
                raise ValueError("Prior override references a shard absent from production input")
            if any(not path.is_file() for path in [self.prior_table, *self.overrides.values()]):
                raise ValueError("Missing prior table")
        self.default_priors = pl.read_parquet(self.prior_table) if self.prior_table else None
        embedding_root = self.root / "item_embeddings"
        meta = json.loads((embedding_root / "data.meta").read_text())
        self.embeddings = np.memmap(embedding_root / "data.memmap", mode="r", dtype=meta["dtype"],
                                    shape=tuple(meta["shape"]), order=meta.get("order", "C"))
        self.cache = None
        if feature_cache:
            source = Path(__file__).with_name("features.py").read_bytes()
            version = hashlib.sha256(source + json.dumps(meta, sort_keys=True).encode()).hexdigest()[:16]
            self.cache = Path(feature_cache) / version
            self.cache.mkdir(parents=True, exist_ok=True)
        self.counts, identifiers = {}, []
        for part in self.parts:
            columns = pl.scan_parquet(part).collect_schema().names()
            if "target" not in columns or "pos" not in columns:
                raise ValueError(f"Production needs targets and original positions: {part.name}")
            metadata = pl.read_parquet(part, columns=["feed_id", "timestamp", "item_id"])
            if metadata["timestamp"].max() >= before_timestamp:
                raise ValueError("Production pretraining must precede randomized validation")
            self.counts[part.name] = (len(metadata), int(metadata["item_id"].list.len().sum()))
            identifiers.append(metadata["feed_id"].to_numpy())
        identifiers = np.concatenate(identifiers)
        if len(np.unique(identifiers)) != len(identifiers):
            raise ValueError("Duplicate production feed IDs across shards")
        self.report = {"feeds": len(identifiers), "candidates": sum(v[1] for v in self.counts.values()),
                       "parts": [p.name for p in self.parts], "streaming": True,
                       "prior_map_sha256": self.prior_map_sha256,
                       "prior_override_parts": sorted(self.overrides)}
        self.last_epoch_counts = None

    def _features(self, part):
        if self.features and (self.features / part.name).is_file():
            return self.features / part.name
        cached = self.cache / part.name if self.cache else None
        if cached and cached.is_file():
            return cached
        frame = candidate_features(part, self.embeddings)
        if cached:
            temporary = cached.with_name(cached.name + f".{os.getpid()}.tmp")
            frame.write_parquet(temporary, compression="zstd")
            temporary.replace(cached)
            return cached
        return frame

    def epoch(self, epoch):
        """Visit every shard and every complete feed exactly once, in seeded order."""
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch]))
        started = time.monotonic()
        totals = {"feeds": 0, "candidates": 0, "parts": 0}
        self.last_epoch_counts = None
        for index in rng.permutation(len(self.parts)):
            part = self.parts[index]
            prior = self.overrides.get(part.name, self.default_priors)
            data = FeedData(self.root, history_limit=self.history_limit, files=[part],
                            features=self._features(part), feature_names=self.feature_names, prior_table=prior)
            data.set_normalization(self.normalization)
            if (len(data), len(data.keys)) != self.counts[part.name]:
                raise ValueError("Production shard counts changed during the run")
            if data.positions.min() < 0 or not torch.isfinite(data.targets).all():
                raise ValueError("Invalid production positions or targets")
            generator = torch.Generator().manual_seed(int(rng.integers(0, 2**63 - 1)))
            batches = DataLoader(data, batch_size=self.batch_size, shuffle=True, generator=generator,
                                 collate_fn=collate_feeds, pin_memory=self.pin_memory, num_workers=0)
            for batch in batches:
                totals["feeds"] += len(batch["user_embedding"])
                totals["candidates"] += int((~batch["candidate_padding"]).sum())
                yield batch
            totals["parts"] += 1
            del data, batches
            if totals["parts"] % 16 == 0 or totals["parts"] == len(self.parts):
                print(json.dumps({"pretrain_epoch": epoch, "stream_progress": totals,
                                  "epoch_elapsed_s": round(time.monotonic() - started, 2)}), flush=True)
        expected = {"feeds": self.report["feeds"], "candidates": self.report["candidates"], "parts": len(self.parts)}
        if totals != expected:
            raise ValueError(f"Incomplete production epoch: {totals} != {expected}")
        self.last_epoch_counts = totals
