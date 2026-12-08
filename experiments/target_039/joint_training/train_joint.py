"""Test the effect of interleaving the same production and randomized updates."""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

HERE = Path(__file__).resolve().parent
if not (HERE / "neural_data.py").is_file():
    ROOT = HERE.parents[2]
    sys.path[:0] = [str(ROOT), str(HERE.parent / "architecture")]
from neural_data import FeedData
from neural_model import HistoryRanker, ranking_loss
from neural_prepare import write_json
from neural_train import FIT_END, TUNE_END, amp_dtype, predictions
from train_density import BOUNDS, SEED, DensityStream, WeightedFeeds, weighted_collate

BATCH = 64
RANDOM_EPOCHS = 8
INTERLEAVED_EPOCHS = 7
PRODUCTION_ORDER = 2
DOMAINS = ("production", "randomized")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def planned_order(arm, production_steps, random_steps, random_tail):
    if (
        arm not in ("sequential", "interleaved")
        or production_steps < 1
        or not (0 < random_tail < random_steps)
    ):
        raise ValueError("Invalid domain order")
    joint_steps = random_steps - random_tail if arm == "interleaved" else 0
    random_emitted = 0
    for index in range(1, production_steps + 1):
        yield "production"
        wanted = (index * joint_steps) // production_steps
        while random_emitted < wanted:
            random_emitted += 1
            yield "randomized"
    yield from ("randomized" for _ in range(random_steps - random_emitted))


class DomainRandom:
    """Independent model-dropout streams for two differently interleaved plans."""

    def __init__(self, device):
        self.device = device
        eligible = [torch.cuda.current_device()] if device == "cuda" else []
        self.states = {}
        for offset, domain in enumerate(DOMAINS):
            with torch.random.fork_rng(devices=eligible):
                torch.manual_seed(SEED + 700 + offset)
                if device == "cuda":
                    torch.cuda.manual_seed(SEED + 700 + offset)
                self.save(domain)

    def save(self, domain):
        get = torch.cuda.get_rng_state if self.device == "cuda" else torch.get_rng_state
        self.states[domain] = get()

    def restore(self, domain):
        put = torch.cuda.set_rng_state if self.device == "cuda" else torch.set_rng_state
        put(self.states[domain])

    def hashes(self):
        return {
            domain: hashlib.sha256(state.numpy().tobytes()).hexdigest()
            for domain, state in self.states.items()
        }


def rate(step, total, warmup):
    warmup = min(warmup, total)
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup - 1)
    return 0.3 + 0.7 * (1 + math.cos(math.pi * progress)) / 2


def uniform_weights(feeds):
    return feeds.select("feed_id", pl.lit(1.0, dtype=pl.Float32).alias("importance"))


class RandomizedStream:
    def __init__(self, data, fit, device, epochs=RANDOM_EPOCHS, batch_size=BATCH, *, seed=SEED):
        self.data = Subset(
            WeightedFeeds(data, uniform_weights(data.feeds)), fit.tolist()
        )
        self.device = device
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.steps_per_epoch = math.ceil(len(fit) / batch_size)
        self.rows = 0
        self.order_hash = hashlib.sha256()

    def __iter__(self):
        for epoch in range(self.epochs):
            generator = torch.Generator().manual_seed(self.seed + 10_000 + epoch)
            loader = DataLoader(
                self.data,
                batch_size=self.batch_size,
                shuffle=True,
                generator=generator,
                collate_fn=weighted_collate,
                pin_memory=(self.device == "cuda"),
            )
            before = self.rows
            for batch, _, ids in loader:
                self.rows += len(ids)
                self.order_hash.update(ids.numpy().tobytes())
                yield batch
            if self.rows - before != len(self.data):
                raise ValueError("Randomized epoch lost fit feeds")


def update_on_domain(
    model, batch, bias, bounds, *, domain, optimizer, scaler, rng, dtype, device
):
    inputs = {
        name: value.to(device, non_blocking=True) for name, value in batch.items()
    }
    has_position = domain == "production"
    if has_position != ("position" in inputs):
        raise ValueError("Unexpected position tensor for supervised domain")
    optimizer.zero_grad(set_to_none=True)
    bias.grad = None
    rng.restore(domain)
    with torch.autocast(device, enabled=(device == "cuda"), dtype=dtype):
        logits = model(inputs).float()
        if has_position:
            buckets = torch.bucketize(inputs["position"].contiguous(), bounds)
            logits = logits + bias[buckets]
        loss = ranking_loss(
            logits, inputs["target"], inputs["candidate_padding"], kind="listnet"
        )
    rng.save(domain)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Nonfinite {domain} ListNet")
    previous = scaler.get_scale()
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    parameters = [*model.parameters(), bias] if has_position else model.parameters()
    nn.utils.clip_grad_norm_(parameters, 1.0)
    scaler.step(optimizer)
    scaler.update()
    return loss.item(), int(scaler.get_scale() < previous)


def train_schedule(model, bias, production, randomized, steps, tail, arm, device):
    optimizers = {
        "production": torch.optim.AdamW(
            [{"params": model.parameters()}, {"params": [bias], "lr": 0.005}],
            lr=0.0001,
            weight_decay=0.01,
        ),
        "randomized": torch.optim.AdamW(
            model.parameters(), lr=0.0001, weight_decay=0.01
        ),
    }
    dtype = amp_dtype(device)
    scalers = {
        name: torch.amp.GradScaler(
            "cuda", enabled=(device == "cuda" and dtype == torch.float16)
        )
        for name in DOMAINS
    }
    rng = DomainRandom(device)
    initial_rng = rng.hashes()
    bounds = torch.tensor(BOUNDS, device=device)
    started = time.monotonic()
    seen = {name: 0 for name in DOMAINS}
    exposures = {name: 0 for name in DOMAINS}
    skips = {name: 0 for name in DOMAINS}
    losses = {name: 0.0 for name in DOMAINS}
    warmup = {"production": 128, "randomized": 16}
    for optimizer in optimizers.values():
        for group in optimizer.param_groups:
            group["base_lr"] = group["lr"]
    model.train()
    for index, domain in enumerate(
        planned_order(arm, steps["production"], steps["randomized"], tail), start=1
    ):
        batch = next(production)[0] if domain == "production" else next(randomized)
        optimizer = optimizers[domain]
        multiplier = rate(seen[domain], steps[domain], warmup[domain])
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * multiplier
        loss, skipped = update_on_domain(
            model,
            batch,
            bias,
            bounds,
            domain=domain,
            optimizer=optimizer,
            scaler=scalers[domain],
            rng=rng,
            dtype=dtype,
            device=device,
        )
        seen[domain] += 1
        skips[domain] += skipped
        exposures[domain] += len(batch["target"])
        losses[domain] += loss
        if index % 512 == 0:
            print(
                json.dumps(
                    {
                        "arm": arm,
                        "updates": seen,
                        "elapsed_s": time.monotonic() - started,
                    }
                ),
                flush=True,
            )
    exhausted = object()
    if (
        seen != steps
        or next(production, exhausted) is not exhausted
        or next(randomized, exhausted) is not exhausted
    ):
        raise ValueError("A matched feed stream did not complete exactly")
    return {
        "updates": seen,
        "skipped_updates": skips,
        "feeds": exposures,
        "mean_objective": {domain: losses[domain] / seen[domain] for domain in DOMAINS},
        "initial_dropout_rng": initial_rng,
        "final_dropout_rng": rng.hashes(),
        "elapsed_s": time.monotonic() - started,
    }


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    checkpoint_path = args.anchor / f"seed-{SEED}/pretrained.pt"
    state = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
    pretraining = json.loads((checkpoint_path.parent / "run.json").read_text())[
        "pretraining"
    ]
    if (
        state["epoch"] != 0
        or state["model_params"]["layers"] != 2
        or pretraining["position_upper_bounds"] != BOUNDS
    ):
        raise ValueError(
            "Expected original r02 checkpoint and production position offsets"
        )
    model = HistoryRanker(**state["model_params"]).to("cuda")
    model.load_state_dict(state["state_dict"], strict=True)
    offset = pretraining["position_bias"]
    if len(offset) != len(BOUNDS) + 1 or not np.isfinite(offset).all():
        raise ValueError("Expected nine finite common position offsets")
    bias = nn.Parameter(torch.tensor(offset, device="cuda"))
    prior = args.prepared / "priors/item_priors.parquet"
    data = FeedData(
        args.prepared / "val",
        features=args.prepared / "features/val",
        prior_table=prior,
        feature_names=state["feature_names"],
        history_limit=state["model_params"]["history_limit"],
    )
    data.set_normalization(state["normalization"])
    timestamps = data.feeds["timestamp"].to_numpy()
    fit, tune, late = (
        np.flatnonzero(mask)
        for mask in (
            timestamps <= FIT_END,
            (timestamps > FIT_END) & (timestamps <= TUNE_END),
            timestamps > TUNE_END,
        )
    )
    if (len(fit), len(tune), len(late)) != (7543, 2069, 4811):
        raise ValueError("Wrong chronological supervision split")
    preparation = json.loads((args.prepared / "preparation.json").read_text())
    stream = DensityStream(
        args.raw,
        history_limit=state["model_params"]["history_limit"],
        feature_names=state["feature_names"],
        normalization=state["normalization"],
        before_timestamp=preparation["splits"]["val"]["timestamp_min"],
        batch_size=BATCH,
        seed=SEED,
        features=args.prepared / "features/train",
        prior_table=prior,
        pin_memory=True,
    )
    production_feeds = uniform_weights(
        pl.scan_parquet(stream.parts).select("feed_id").collect()
    )
    if production_feeds.height != 393_910 or stream.report["candidates"] != 30_867_220:
        raise ValueError("Wrong paired production budget")
    randomized = RandomizedStream(data, fit, "cuda")
    steps = {
        "production": sum(
            math.ceil(count / BATCH) for count, _ in stream.counts.values()
        ),
        "randomized": randomized.steps_per_epoch * RANDOM_EPOCHS,
    }
    if steps != {"production": 6186, "randomized": 944}:
        raise ValueError("Unexpected fixed optimizer step budget")
    schedule = train_schedule(
        model,
        bias,
        stream.weighted_epoch(PRODUCTION_ORDER, production_feeds),
        iter(randomized),
        steps,
        randomized.steps_per_epoch * (RANDOM_EPOCHS - INTERLEAVED_EPOCHS),
        args.arm,
        "cuda",
    )
    if schedule["feeds"] != {"production": 393_910, "randomized": 7543 * RANDOM_EPOCHS}:
        raise ValueError("Wrong final paired supervision budget")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.save(
        {**state, "state_dict": model.state_dict(), "epoch": RANDOM_EPOCHS},
        args.output / "model.pt",
    )
    score_args = SimpleNamespace(device="cuda", batch_size=BATCH)
    framed = predictions(model, data, np.r_[tune, late], score_args)
    tuning = (
        data.feeds[tune].select("feed_id").with_columns(pl.lit(True).alias("tuning"))
    )
    framed.join(tuning, on="feed_id", how="left", validate="m:1").with_columns(
        pl.col("tuning").fill_null(False)
    ).write_parquet(args.output / "validation_predictions.parquet", compression="zstd")
    result = {
        "state": "completed",
        "arm": args.arm,
        "seed": SEED,
        "schedule": schedule,
        "production_counts": stream.last_epoch_counts,
        "production_feed_order_sha256": stream.stream_sha256,
        "randomized_feed_order_sha256": randomized.order_hash.hexdigest(),
        "anchor_sha256": digest(checkpoint_path),
        "split_counts": {"fit": len(fit), "tune": len(tune), "late": len(late)},
        "absolute_bias": bias.detach().tolist(),
    }
    write_json(args.output / "run.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("anchor", "prepared", "raw", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--arm", choices=("sequential", "interleaved"), required=True)
    train(p.parse_args())
