"""Present full original feeds from multiple shards to the published fine-tuner."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from .. import train


class Slates(SimpleNamespace):
    def __len__(self):
        return len(self.feed)


class Split:
    def __init__(self, which, device, planner):
        from ..collab_input.adapter import check_coordinates
        from ..population import features as graph_features
        from . import features
        self.device = torch.device(device)
        self.which = which
        self._planner = planner
        native = [train.load_shard(which, part) for part in train.parts(which)]
        for shard in native:
            check_coordinates(shard)
        fields = (*train.GPUBlock.histories, *train.GPUBlock.candidates,
                  "user", "size", "hlen", "x", "rank2", "uid", "feed", "iid", "timestamp")
        self.slates = Slates(**{k: np.concatenate([getattr(s, k) for s in native]) for k in fields})
        sizes = self.slates.size
        self.slates.offset = np.r_[0, np.cumsum(sizes, dtype="i8")]
        if self.slates.offset[-1] != len(self.slates.iid) or len(np.unique(self.slates.feed)) != len(sizes):
            raise ValueError("Invalid merged menus")
        self.feeds_by_part = {}
        start = 0
        for shard in native:
            self.feeds_by_part[shard.part] = (shard, start)
            lo = self.slates.offset[start]
            if not np.array_equal(shard.offset, self.slates.offset[start:start + len(shard) + 1] - lo):
                raise ValueError("Local candidate addresses differ from the merged block")
            start += len(shard)
        self.block, self.bank = train.compact_block(self.slates, train.vectors(which), device)
        graph = np.concatenate([np.load(graph_features.cache_path(which, s.part), mmap_mode="r") for s in native])
        if graph.shape != (len(self.slates.iid), graph_features.DIM) or not np.isfinite(graph).all():
            raise ValueError("Graph columns do not cover the requested split")
        self.graph = torch.as_tensor(graph, device=device)
        self.extra_values = np.concatenate([features.matrix(s) for s in native]).astype("f4", copy=False)
        if self.extra_values.shape != (len(graph), len(features.NAMES)) or not np.isfinite(self.extra_values).all():
            raise ValueError("Fine-tune inputs do not cover the requested split")
        self.finetune_extras = None
        self.feed_sizes = sizes.astype("i8")
        self.user_ids = self.slates.uid

    def scaler(self, ids):
        selected = np.zeros(len(self.feed_sizes), dtype=bool)
        selected[ids] = True
        rows = np.flatnonzero(np.repeat(selected, self.feed_sizes))
        n = self.extra_values.shape[1]
        sums, squares = np.zeros(n), np.zeros(n)
        for lo in range(0, len(rows), 32768):
            values = self.extra_values[rows[lo:lo + 32768]].astype("f8")
            sums += values.sum(axis=0)
            squares += np.square(values).sum(axis=0)
        mean = sums / len(rows)
        std = np.sqrt(np.maximum(0, squares / len(rows) - mean**2))
        return mean.astype("f4"), np.where(std > 1e-6, std, 1).astype("f4")

    def apply_scaler(self, mean, std):
        x = ((self.extra_values - mean) / std).clip(-6, 6)
        self.finetune_extras = torch.as_tensor(x, device=self.device)

    def plan_batches(self, *args, **kwargs):
        return self._planner(self, *args, **kwargs)

    def gather(self, ids):
        batch = train.convert(self.block, ids, self.bank)
        gr = self.graph[batch.candidate_row].float().clamp_(-10, 10)
        gr.masked_fill_(~batch.candidate_mask[..., None], 0)
        ex = self.finetune_extras[batch.candidate_row].masked_fill(~batch.candidate_mask[..., None], 0)
        return replace(batch, inputs=torch.cat((batch.inputs, gr), dim=-1), finetune_extras=ex)

    def keys(self):
        return pl.DataFrame(dict(feed_id=np.repeat(self.slates.feed, self.feed_sizes), item_id=self.slates.iid))

    def time_order(self, ids):
        return ids[np.lexsort((self.slates.feed[ids], self.slates.timestamp[ids]))]

    def temporal_fit(self):
        from .. import evaluate as ev
        with np.load(ev.DATA) as data:
            canonical = data["f"][data["off"][:-1]]
            outer_keys = canonical[data["early"] | data["late"]]
        outer = np.isin(self.slates.feed, outer_keys)
        forbidden = self.user_ids[outer & (self.user_ids > 0)]
        fit = (self.slates.timestamp <= 1790110848) & ~np.isin(self.user_ids, forbidden)
        if outer.sum() != 6880 or fit.sum() != 7533 or np.any(outer & fit):
            raise ValueError("Unexpected temporal roster")
        if self.slates.timestamp[fit].max() >= self.slates.timestamp[outer].min():
            raise ValueError("Training menus must precede both evaluation windows")
        return self.time_order(np.flatnonzero(fit)), self.time_order(np.flatnonzero(outer))

    @torch.inference_mode()
    def predict(self, model, ids=None, *, max_feeds=64):
        # Keep native CPU inference batches, including their original padding.
        # Subselect predictions only after the forward pass for numerical parity.
        scores = np.full(len(self.slates.iid), np.nan, dtype="f4")
        selected = np.ones(len(self.feed_sizes), bool) if ids is None else np.isin(np.arange(len(self.feed_sizes)), ids)
        rng = np.random.default_rng(99)
        model.eval()
        for shard, start in self.feeds_by_part.values():
            for local in train.batches(shard, np.arange(len(shard)), max_feeds, rng, False):
                native = start + local
                if not selected[native].any():
                    continue
                batch = self.gather(native)
                dense = model.dense_features(batch)
                with torch.autocast(self.device.type, dtype=torch.bfloat16):
                    values = model(batch, dense)
                rows = batch.candidate_row[batch.candidate_mask].cpu().numpy()
                scores[rows] = values[batch.candidate_mask].float().cpu().numpy()
        keep = np.repeat(selected, self.feed_sizes)
        if not np.isfinite(scores[keep]).all():
            raise ValueError("Missing native OOF predictions")
        return self.keys().filter(pl.Series(keep)).with_columns(pl.Series("score", scores[keep])).sort("feed_id","item_id")
