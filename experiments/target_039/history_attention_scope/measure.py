"""Measure how much of the released history the r02 checkpoint uses."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import polars as pl
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.event_filter.measure import CHECKPOINT
from experiments.target_039.observation_model.neural_cache import load_data
from experiments.target_039.terminal_mask.measure import FEATURES, SEED, VAL, evaluate
from neural_data import collate_feeds
from neural_model import HistoryRanker
from neural_train import FIT_END, TUNE_END

ARMS = ("full", "recent64", "recent128", "semantic", "random")
WINDOWS = ((32, 64), (64, 128), (128, 256))
ARCHIVE = Path("/tmp/avito-fulltrain/results/train-r02/seed-666/validation_predictions.parquet")


def keep_half(priority, eligible):
    order = priority.masked_fill(~eligible, -torch.inf).argsort(dim=-1, descending=True, stable=True)
    count = (eligible.sum(dim=-1, keepdim=True) + 1) // 2
    return (order.argsort(dim=-1) < count) & eligible


def restricted_edges(batch, feed_ids):
    history_length = batch["history_padding"].shape[1]
    real_items = ~batch["candidate_padding"] & batch["candidate_embeddings"].ne(0).any(dim=2)
    real_history = ~batch["history_padding"] & batch["history_embeddings"].ne(0).any(dim=2)
    available = real_items[:, :, None] & real_history[:, None, :]
    cosine = F.normalize(batch["candidate_embeddings"], dim=2) @ F.normalize(
        batch["history_embeddings"], dim=2).transpose(1, 2)
    priorities = np.zeros(cosine.shape, dtype=np.float32)
    candidate_counts = (~batch["candidate_padding"]).sum(dim=1).tolist()
    history_counts = (~batch["history_padding"]).sum(dim=1).tolist()
    for row, (feed, n, h) in enumerate(zip(feed_ids, candidate_counts, history_counts)):
        priorities[row, :n, :h] = np.random.default_rng(int(feed) ^ SEED).random((n, h), dtype=np.float32)
    random = torch.from_numpy(priorities)
    same_category = batch["candidate_category"][:, :, None] == batch["history_category"][:, None, :]
    semantic = torch.zeros_like(available)
    shuffled = torch.zeros_like(available)
    for left, right in WINDOWS:
        if left >= history_length:
            continue
        window = slice(left, right)
        for equal_category in (False, True):
            eligible = available[:, :, window] & (same_category[:, :, window] == equal_category)
            content = keep_half(cosine[:, :, window], eligible)
            control = keep_half(random[:, :, window], eligible)
            if not torch.equal(content.sum(dim=-1), control.sum(dim=-1)):
                raise ValueError("Semantic and random mask budgets differ within a history stratum")
            semantic[:, :, window] |= eligible & ~content
            shuffled[:, :, window] |= eligible & ~control
    return semantic, shuffled, available


class HistoryMask:
    """Intercept only candidate-to-history attention; retain all other edges."""

    def __init__(self, model):
        self.nhead = model.encoder.layers[0].self_attn.num_heads
        self.blocked = None
        self.hook = model.encoder.register_forward_pre_hook(self.update, with_kwargs=True)

    def update(self, _module, args, kwargs):
        if self.blocked is None:
            return None
        batch, candidates, history = self.blocked.shape
        base = kwargs["mask"]
        total = 1 + history + candidates
        if args[0].shape[:2] != (batch, total) or base.shape != (total, total):
            raise ValueError("Unexpected token layout")
        changed = base.expand(batch, self.nhead, total, total).clone()
        changed[:, :, 1 + history:, 1:1 + history] |= self.blocked[:, None]
        return args, {**kwargs, "mask": changed.reshape(batch * self.nhead, total, total)}

    def __enter__(self):
        return self

    def __exit__(self, _type, _value, _traceback):
        self.hook.remove()


def crop_history(batch, length):
    return {key: value[:, :length] if key.startswith("history_") else value for key, value in batch.items()}


@torch.inference_mode()
def infer(model, data, held, batch_size):
    raw_sizes = np.diff(data.offsets)
    histories = np.diff(data.history_offsets)[held]
    order = held[np.lexsort((raw_sizes[held], histories // 16))]
    values = {mode: np.full(len(data.keys), np.nan, dtype=np.float32) for mode in ARMS}
    feed_ids = data.feeds["feed_id"].to_numpy()
    support = dict(eligible_pairs=0, masked_pairs=0, changed_feeds=0)
    with HistoryMask(model) as scope:
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            batch = collate_feeds([data[int(i)] for i in indices])
            valid = ~batch["candidate_padding"]
            rows = np.concatenate([np.arange(data.offsets[i], data.offsets[i + 1]) for i in indices])
            scope.blocked = None
            full = model(batch)
            values["full"][rows] = full[valid].numpy()
            history_counts = (~batch["history_padding"]).sum(dim=1)
            for length in (64, 128):
                predicted = full
                if (history_counts > length).any():
                    abbreviated = model(crop_history(batch, length))
                    predicted = torch.where(history_counts[:, None] > length, abbreviated, full)
                values[f"recent{length}"][rows] = predicted[valid].numpy()
            semantic, random, available = restricted_edges(batch, feed_ids[indices])
            for mode, mask in (("semantic", semantic), ("random", random)):
                scope.blocked = mask
                changed = mask.any(dim=(1, 2))
                predicted = torch.where(changed[:, None], model(batch), full) if changed.any() else full
                values[mode][rows] = predicted[valid].numpy()
            support["eligible_pairs"] += int(available.sum())
            support["masked_pairs"] += int(semantic.sum())
            support["changed_feeds"] += int((semantic != random).any(dim=(1, 2)).sum())
            if (start // batch_size + 1) % 64 == 0 or start + batch_size >= len(order):
                print(json.dumps({"held_feeds_scored": min(start + batch_size, len(order))}), flush=True)
    frame = data.keys.with_columns(pl.Series("target", data.targets.numpy(), dtype=pl.Int8))
    result = {}
    for name, array in values.items():
        finite = np.isfinite(array)
        if finite.sum() != raw_sizes[held].sum():
            raise ValueError(f"Incomplete held-out score coverage: {name}")
        result[name] = frame.filter(finite).with_columns(pl.Series("score", array[finite])).sort("feed_id", "item_id")
    return result, support


def run(args):
    torch.set_num_threads(args.threads)
    started = time.monotonic()
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = HistoryRanker(**checkpoint["model_params"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    data = load_data(VAL, FEATURES, checkpoint)
    timestamps = data.feeds["timestamp"].to_numpy()
    held = np.flatnonzero(timestamps > FIT_END)
    raw_lengths = (pl.scan_parquet(sorted((VAL / "impressions").glob("*.parquet")))
                   .filter(pl.col("timestamp") > FIT_END)
                   .select("feed_id", pl.col("history__item_id").list.len().alias("history_length"))
                   .sort("feed_id").collect())
    if len(held) != 6880 or model.history_limit != 256:
        raise ValueError("Expected canonical model and evaluation split")
    metadata = data.feeds[held].join(raw_lengths, on="feed_id", validate="1:1").sort("feed_id")
    raw_stats = {}
    for name, subset in (("early", metadata.filter(pl.col("timestamp") <= TUNE_END)),
                         ("late", metadata.filter(pl.col("timestamp") > TUNE_END))):
        lengths = subset["history_length"].to_numpy()
        raw_stats[name] = {"feeds": len(lengths), "maximum": int(lengths.max()),
                           "greater_than_64": int((lengths > 64).sum()),
                           "greater_than_128": int((lengths > 128).sum()),
                           "greater_than_256": int((lengths > 256).sum())}
    print(json.dumps({"released_history": raw_stats}), flush=True)
    predicted, support = infer(model, data, held, args.batch_size)
    baseline = pl.read_parquet(ARCHIVE).sort("feed_id", "item_id")
    if not baseline.select("feed_id", "item_id", "target").equals(predicted["full"].select("feed_id", "item_id", "target")):
        raise ValueError("Fresh inference differs from original keys or labels")
    parity = np.abs(baseline["score"].to_numpy() - predicted["full"]["score"].to_numpy())
    pairs = (
        ("full", "recent64"), ("full", "recent128"), ("recent128", "recent64"),
        ("semantic", "random"), ("semantic", "full"), ("random", "full"),
        ("preserve_sid_semantic", "preserve_sid_random"),
        ("preserve_sid_semantic", "preserve_sid_full"), ("preserve_sid_semantic", "sid"),
    )
    groups = metadata.select("feed_id", (pl.col("history_length") > 128).alias("long_history"))
    return {"checkpoint_sha256": digest(CHECKPOINT), "source_score_sha256": digest(ARCHIVE),
            "maximum_logit_difference_full_to_archive": float(parity.max()),
            "released_history": raw_stats, "attention_mask": support,
            "splits": evaluate(data, predicted, pairs, groups),
            "elapsed_seconds": time.monotonic() - started}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n")
