"""Train matched r02 late-interaction arms on production and randomized feeds."""

import argparse
import hashlib
import json
import math
import time
from itertools import islice
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from torch import nn

from assess_interaction import ARMS, Reference, raw_validation, tuning_score
from compare import digest
from evaluate import write_submission
from model import from_checkpoint, save_state
from neural_data import FeedData
from neural_prepare import write_json
from neural_train import FIT_END, TUNE_END, amp_dtype, predictions
from objective import experiment_loss
from train_density import BOUNDS, SEED, DensityStream
from train_joint import RandomizedStream, uniform_weights

BATCH = 32
EVENTS = 64
PRODUCTION_ORDER = 2
RANDOM_EPOCHS = 8
SOURCE_COUNTS = {"parts": 64, "feeds": 393_910, "candidates": 30_867_220}
STEPS = {"production": 12_335, "randomized": 1888}


def move(batch, device):
    return {name: value.to(device, non_blocking=True) for name, value in batch.items()}


def loss_on(model, batch, device, dtype, arm, offset=None, bounds=None):
    with torch.autocast(device, dtype=dtype, enabled=device == "cuda"):
        scores = model(batch).float()
        if offset is not None:
            scores = scores + offset[torch.bucketize(batch["position"].contiguous(), bounds)]
        loss = experiment_loss(
            scores, batch["target"], batch["candidate_padding"], batch["candidate_category"], arm,
        )
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite late-interaction loss")
    return loss


def probe(model, batch, offset, bounds, arm, device, warm=2, measured=5):
    """Time repeated AMP forward, backward and optimizer steps at actual worst padded shape."""
    model.train()
    dtype = amp_dtype(device)
    inputs = move(batch, device)
    # Zero-rate AdamW allocates the real optimizer state without changing checkpoint weights.
    params = [*model.parameters(), offset]
    optimizer = torch.optim.AdamW(params, lr=0.0)
    scaler = torch.amp.GradScaler(device, enabled=dtype == torch.float16)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(warm + measured):
        if device == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = loss_on(model, inputs, device, dtype, arm, offset, bounds)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = nn.utils.clip_grad_norm_(params, 1.0)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        if i >= warm and old_scale == scaler.get_scale():
            if not norm.isfinite() or float(norm) <= 0:
                raise FloatingPointError("Worst-shape backward produced an invalid gradient")
            times.append(elapsed)
    optimizer.zero_grad(set_to_none=True)
    if not times:
        raise FloatingPointError("Worst-shape probe had no finite optimizer step")
    step_time = median(times)
    return {
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "amp_dtype": str(dtype), "batch": inputs["position"].shape[0],
        "padded_candidates": inputs["position"].shape[1],
        "padded_r02_history": inputs["history_padding"].shape[1],
        "interaction_history_cap": model.interaction.event_limit,
        "successful_timing_samples": len(times), "seconds_per_step_median": step_time,
        "rough_total_training_hours_worst_batch_excluding_io": step_time * sum(STEPS.values()) / 3600,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
        "loss": float(loss.detach()), "offset_gradient_norm_included": True,
    }


def prepare_feed(prepared, split, anchor):
    data = FeedData(
        prepared / split, features=prepared / "features" / split,
        prior_table=prepared / "priors/item_priors.parquet",
        feature_names=anchor["feature_names"], history_limit=anchor["model_params"]["history_limit"],
    )
    data.set_normalization(anchor["normalization"])
    return data


def update_epoch(model, batches, optimizer, scaler, device, arm, offset=None, bounds=None):
    model.train()
    dtype = amp_dtype(device)
    params = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    feeds, steps, skipped, total = 0, 0, 0, 0.0
    elapsed_start = time.perf_counter()
    for batch in batches:
        batch = move(batch, device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_on(model, batch, device, dtype, arm, offset, bounds)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=not scaler.is_enabled())
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        skipped += int(scaler.get_scale() < old_scale)
        count = batch["candidate_padding"].shape[0]
        feeds += count
        steps += 1
        total += float(loss.detach()) * count
    return {"feeds": feeds, "steps": steps, "amp_skipped": skipped, "loss": total / feeds,
            "time_s": time.perf_counter() - elapsed_start}


def optimizer_for(model, offset=None):
    backbone = [parameter for name, parameter in model.named_parameters() if not name.startswith("interaction.")]
    groups = [{"params": backbone, "lr": 0.0001}, {"params": model.interaction.parameters(), "lr": 0.0003}]
    if offset is not None:
        groups.append({"params": [offset], "lr": 0.005})
    return torch.optim.AdamW(groups, weight_decay=0.01)


def cuda_rng():
    return hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest()


def train(args):
    torch.set_num_threads(2)
    device = "cuda"
    seed = args.seed
    anchor_path = args.original / f"seed-{seed}" / "pretrained.pt"
    anchor = torch.load(anchor_path, map_location="cpu", weights_only=True)
    source_run = json.loads((anchor_path.parent / "run.json").read_text())
    production_meta = source_run["pretraining"]
    biases = production_meta["position_bias"]
    if (
        source_run["config"]["seed"] != seed or anchor["epoch"] != 0 or anchor["model_params"]["layers"] != 2
        or production_meta["position_upper_bounds"] != BOUNDS
        or len(biases) != len(BOUNDS) + 1 or not np.isfinite(biases).all()
    ):
        raise ValueError("Invalid archived r02 production checkpoint or position offsets")
    model = from_checkpoint(anchor, seed=seed, event_limit=EVENTS).to(device)
    offsets = nn.Parameter(torch.tensor(biases, dtype=torch.float32, device=device))
    bounds = torch.tensor(BOUNDS, device=device)
    args.output.mkdir(parents=True, exist_ok=False)
    preflight = probe(
        model, torch.load(args.memory_batch, map_location="cpu", weights_only=True),
        offsets, bounds, args.arm, device,
    )
    if preflight["batch"] != BATCH:
        raise ValueError("Wrong worst-shape batch size")
    write_json(args.output / "cuda-preflight.json", preflight)
    print(json.dumps({"arm": args.arm, "preflight": preflight}), flush=True)

    preparation = json.loads((args.prepared / "preparation.json").read_text())
    source = DensityStream(
        args.raw, history_limit=anchor["model_params"]["history_limit"],
        feature_names=anchor["feature_names"], normalization=anchor["normalization"],
        before_timestamp=preparation["splits"]["val"]["timestamp_min"], batch_size=BATCH,
        seed=seed, features=args.prepared / "features/train",
        prior_table=args.prepared / "priors/item_priors.parquet", pin_memory=True,
    )
    source_weights = uniform_weights(pl.scan_parquet(source.parts).select("feed_id").collect())
    if (
        source_weights.height != SOURCE_COUNTS["feeds"]
        or source_weights["feed_id"].n_unique() != SOURCE_COUNTS["feeds"]
        or source.report["candidates"] != SOURCE_COUNTS["candidates"]
        or sum(math.ceil(count / BATCH) for count, _ in source.counts.values()) != STEPS["production"]
    ):
        raise ValueError("Wrong production supervision or step budget")
    # Restore the matching CUDA dropout state after the memory probe.
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng_start = cuda_rng()
    optimizer = optimizer_for(model, offsets)
    scaler = torch.amp.GradScaler(device, enabled=amp_dtype(device) == torch.float16)
    production = update_epoch(
        model, (batch for batch, _ in source.weighted_epoch(PRODUCTION_ORDER, source_weights)),
        optimizer, scaler, device, args.arm, offsets, bounds,
    )
    if (
        source.last_epoch_counts != SOURCE_COUNTS or production["steps"] != STEPS["production"]
        or production["feeds"] != SOURCE_COUNTS["feeds"]
    ):
        raise ValueError("Production stream did not use the full common supervision budget")
    production.update(
        feed_order_sha256=source.stream_sha256, checkpoint_sha256=digest(anchor_path),
        rng_start=rng_start, rng_end=cuda_rng(), position_bias=offsets.detach().tolist(),
    )
    write_json(args.output / "production.json", production)
    del optimizer, source, source_weights
    fit_randomized(args, anchor, model, production, device, seed=seed)


def fit_randomized(args, anchor, model, production, device, resume=None, *, seed=SEED):
    """Select the best of epoch zero and the eight fixed randomized epochs."""
    validation = prepare_feed(args.prepared, "val", anchor)
    timestamps = validation.feeds["timestamp"].to_numpy()
    fit, tune, late = (
        np.flatnonzero(mask) for mask in (
            timestamps <= FIT_END, (timestamps > FIT_END) & (timestamps <= TUNE_END), timestamps > TUNE_END,
        )
    )
    if (len(fit), len(tune), len(late)) != (7543, 2069, 4811):
        raise ValueError("Wrong frozen randomized split")
    raw_val = args.prepared / "val/impressions"
    expected, _ = raw_validation(raw_val)
    reference = Reference(args.original, raw_val, expected, True)
    inference = SimpleNamespace(device=device, batch_size=BATCH)
    randomized = RandomizedStream(validation, fit, device, epochs=RANDOM_EPOCHS, batch_size=BATCH, seed=seed)
    queue = iter(randomized)
    optimizer = optimizer_for(model)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=0.00001)
    scaler = torch.amp.GradScaler(device, enabled=amp_dtype(device) == torch.float16)
    torch.cuda.manual_seed_all(seed + 2000)
    fit_rng_start = cuda_rng()
    initial = tuning_score(reference, predictions(model, validation, tune, inference))
    selected_epoch, best, epochs = 0, initial, [{"epoch": 0, "tune_fixed_slots": initial}]
    model_path = args.output / "model.pt"
    torch.save({**save_state(anchor, model), "epoch": 0}, model_path)
    for epoch in range(1, RANDOM_EPOCHS + 1):
        stats = update_epoch(
            model, islice(queue, randomized.steps_per_epoch), optimizer, scaler, device, "broad"
        )
        schedule.step()
        if stats["feeds"] != len(fit) or stats["steps"] != randomized.steps_per_epoch:
            raise ValueError("Incomplete randomized training epoch")
        tune_ndcg = tuning_score(reference, predictions(model, validation, tune, inference))
        stats.update(epoch=epoch, tune_fixed_slots=tune_ndcg)
        epochs.append(stats)
        print(json.dumps({"arm": args.arm, "fit_epoch": stats}), flush=True)
        if tune_ndcg > best:
            best, selected_epoch = tune_ndcg, epoch
            torch.save({**save_state(anchor, model), "epoch": epoch}, model_path)
    if (
        next(queue, None) is not None or randomized.rows != RANDOM_EPOCHS * len(fit)
        or sum(epoch["steps"] for epoch in epochs[1:]) != STEPS["randomized"]
    ):
        raise ValueError("Wrong common randomized update count")
    fit_rng_end = cuda_rng()
    del optimizer, randomized.data, reference
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True)["state_dict"])
    scores = predictions(model, validation, np.r_[tune, late], inference)
    tune_feeds = validation.feeds[tune].select("feed_id").with_columns(pl.lit(True).alias("tuning"))
    scores.join(tune_feeds, on="feed_id", how="left", validate="m:1").with_columns(
        pl.col("tuning").fill_null(False)
    ).write_parquet(args.output / "validation_predictions.parquet", compression="zstd")
    del validation, scores
    test = prepare_feed(args.prepared, "test", anchor)
    test_scores = predictions(model, test, np.arange(len(test)), inference)
    write_submission(test_scores, args.prepared / "sample_submission.parquet", args.output / "submission.parquet")
    result = {
        "state": "completed", "arm": args.arm, "seed": seed,
        "selected_epoch": selected_epoch, "tune_fixed_slots": best, "epochs": epochs,
        "randomized_order_sha256": randomized.order_hash.hexdigest(),
        "randomized_rng_start": fit_rng_start, "randomized_rng_end": fit_rng_end,
        "fit_counts": {"fit": len(fit), "tuning": len(tune), "late": len(late)},
        "production": production,
    }
    if resume is not None:
        result["resume"] = resume
    write_json(args.output / "run.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "prepared", "raw", "memory-batch", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--seed", type=int, default=SEED)
    train(parser.parse_args())
