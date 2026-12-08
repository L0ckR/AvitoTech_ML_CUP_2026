"""Run one matched production continuation with per-feed density weights."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from neural_data import FeedData, collate_feeds
from neural_model import HistoryRanker
from neural_prepare import write_json
from neural_stream import ProductionStream
from neural_train import amp_dtype

BOUNDS = [0, 2, 4, 9, 19, 39, 79, 159]
SEED = 666


class WeightedFeeds(Dataset):
    def __init__(self, feeds, weights):
        joined = feeds.feeds.select("feed_id").join(
            weights, on="feed_id", validate="1:1", maintain_order="left"
        )
        if joined.height != len(feeds) or joined["importance"].null_count():
            raise ValueError("Coverage mismatch in feed weights")
        self.feeds = feeds
        self.weights = torch.tensor(
            joined["importance"].to_numpy(), dtype=torch.float32
        )
        self.ids = torch.tensor(joined["feed_id"].to_numpy(), dtype=torch.int32)

    def __len__(self):
        return len(self.feeds)

    def __getitem__(self, index):
        return self.feeds[index], self.weights[index], self.ids[index]


def weighted_collate(entries):
    feeds, importance, ids = zip(*entries)
    return collate_feeds(feeds), torch.stack(importance), torch.stack(ids)


class DensityStream(ProductionStream):
    def weighted_epoch(self, epoch, weights):
        order = np.random.default_rng(np.random.SeedSequence([self.seed, epoch]))
        totals = {"feeds": 0, "candidates": 0, "parts": 0}
        self.last_epoch_counts = None
        stream_hash = hashlib.sha256()
        started = time.monotonic()
        for part_index in order.permutation(len(self.parts)):
            part = self.parts[part_index]
            data = FeedData(
                self.root,
                history_limit=self.history_limit,
                files=[part],
                features=self._features(part),
                feature_names=self.feature_names,
                prior_table=self.default_priors,
            )
            data.set_normalization(self.normalization)
            if (len(data), len(data.keys)) != self.counts[part.name]:
                raise ValueError("Production shard counts changed")
            if data.positions.min() < 0 or not torch.isfinite(data.targets).all():
                raise ValueError("Invalid production positions or labels")
            generator = torch.Generator().manual_seed(int(order.integers(0, 2**63 - 1)))
            batches = DataLoader(
                WeightedFeeds(data, weights),
                batch_size=self.batch_size,
                shuffle=True,
                generator=generator,
                collate_fn=weighted_collate,
                pin_memory=self.pin_memory,
            )
            for batch, importance, ids in batches:
                totals["feeds"] += len(ids)
                totals["candidates"] += int((~batch["candidate_padding"]).sum())
                stream_hash.update(ids.numpy().tobytes())
                yield batch, importance
            totals["parts"] += 1
            del data, batches
            if totals["parts"] % 16 == 0 or totals["parts"] == len(self.parts):
                print(
                    json.dumps(
                        {
                            "production": totals,
                            "elapsed_s": round(time.monotonic() - started, 2),
                        }
                    ),
                    flush=True,
                )
        if totals != {
            "feeds": self.report["feeds"],
            "candidates": self.report["candidates"],
            "parts": len(self.parts),
        }:
            raise ValueError("Incomplete production stream")
        self.last_epoch_counts = totals
        self.stream_sha256 = stream_hash.hexdigest()


def weighted_listnet(scores, targets, padding, importance):
    scores, targets = scores.float(), targets.float()
    positive = targets.masked_fill(padding, 0)
    count = positive.sum(dim=-1)
    log_probability = F.log_softmax(scores.masked_fill(padding, -1e9), dim=-1)
    cross_entropy = -(positive * log_probability).sum(dim=-1) / count.clamp_min(1)
    weight = importance * (count > 0)
    return (cross_entropy * weight).sum() / weight.sum().clamp_min(1)


def rng_hash():
    return hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("main-root", "prepared", "raw", "output", "weights"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    parser.add_argument("--arm", choices=("control", "density"), required=True)
    args = parser.parse_args()
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(2)
    src = args.main_root / f"seed-{SEED}"
    checkpoint_path = src / "pretrained.pt"
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    previous = json.loads((src / "run.json").read_text())
    pretraining = previous["pretraining"]
    if state["epoch"] != 0 or pretraining["position_upper_bounds"] != BOUNDS:
        raise ValueError("Need the original production checkpoint and offset table")
    model = HistoryRanker(**state["model_params"]).cuda()
    model.load_state_dict(state["state_dict"])
    preparation = json.loads((args.prepared / "preparation.json").read_text())
    stream = DensityStream(
        args.raw,
        history_limit=state["model_params"]["history_limit"],
        feature_names=state["feature_names"],
        normalization=state["normalization"],
        before_timestamp=preparation["splits"]["val"]["timestamp_min"],
        batch_size=64,
        seed=SEED,
        features=args.prepared / "features/train",
        prior_table=args.prepared / "priors/item_priors.parquet",
        pin_memory=True,
    )
    weights = pl.read_parquet(args.weights)
    if (
        weights.height != stream.report["feeds"]
        or not weights["importance"].is_finite().all()
        or not weights["importance"].is_between(0.3, 3.2).all()
    ):
        raise ValueError("Invalid prespecified density weights")
    position_bias = nn.Parameter(
        torch.tensor(pretraining["position_bias"], device="cuda")
    )
    parameters = [*model.parameters(), position_bias]
    optimizer = torch.optim.AdamW(
        [{"params": model.parameters()}, {"params": [position_bias], "lr": 0.005}],
        lr=0.0001,
        weight_decay=0.01,
    )
    bounds = torch.tensor(BOUNDS, device="cuda")
    dtype = amp_dtype("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    initial_rng = rng_hash()
    steps, skipped, loss_sum, rows = 0, 0, 0.0, 0
    model.train()
    for batch, importance in stream.weighted_epoch(2, weights):
        batch = {name: values.cuda(non_blocking=True) for name, values in batch.items()}
        weight = importance.cuda(non_blocking=True)
        if args.arm == "control":
            weight = torch.ones_like(weight)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype):
            buckets = torch.bucketize(batch["position"].contiguous(), bounds)
            scores = model(batch).float() + position_bias[buckets]
            loss = weighted_listnet(
                scores, batch["target"], batch["candidate_padding"], weight
            )
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite production loss")
        scale = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(parameters, 1.0)
        scaler.step(optimizer)
        scaler.update()
        skipped += int(scaler.get_scale() < scale)
        steps += 1
        rows += len(weight)
        loss_sum += loss.item() * len(weight)
    if rows != weights.height:
        raise ValueError("Continuation lost source feeds")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.save(
        dict(state, state_dict=model.state_dict(), epoch=0), args.output / "warm.pt"
    )
    report = {
        "arm": args.arm,
        "steps": steps,
        "skipped_scaler_steps": skipped,
        "counts": stream.last_epoch_counts,
        "listnet": loss_sum / rows,
        "absolute_bias": position_bias.detach().tolist(),
        "initial_cuda_rng": initial_rng,
        "final_cuda_rng": rng_hash(),
        "ordered_feed_sha256": stream.stream_sha256,
        "source_checkpoint_sha256": hashlib.sha256(
            checkpoint_path.read_bytes()
        ).hexdigest(),
        "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
    }
    write_json(args.output / "production.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
