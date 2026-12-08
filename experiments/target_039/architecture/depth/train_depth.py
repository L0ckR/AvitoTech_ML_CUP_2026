"""Train a two- or four-layer continuation on a common weighted feed stream."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn

from compare import digest
from grow_checkpoint import make_model
from neural_prepare import write_json
from neural_train import amp_dtype
from train_density import BOUNDS, SEED, DensityStream, rng_hash, weighted_listnet

BATCH = 32
EPOCH_ORDER = 3


def move_batch(batch, device):
    return {name: value.to(device, non_blocking=True) for name, value in batch.items()}


def production_loss(model, batch, importance, offsets, bounds, device, dtype):
    with torch.autocast(device, dtype=dtype, enabled=(device == "cuda")):
        bucket = torch.bucketize(batch["position"].contiguous(), bounds)
        score = model(batch).float() + offsets[bucket]
        loss = weighted_listnet(
            score, batch["target"], batch["candidate_padding"], importance
        )
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite production ListNet")
    return loss


def memory_smoke(model, batch, offset_parameter, bounds, device):
    """Fit the worst padded training shape through forward and backward."""
    model.train()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    inputs = move_batch(batch, device)
    importance = torch.ones(len(inputs["position"]), dtype=torch.float32, device=device)
    loss = production_loss(
        model, inputs, importance, offset_parameter, bounds, device, amp_dtype(device)
    )
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    if (
        not gradients
        or not all(g.isfinite().all() for g in gradients)
        or not any(g.ne(0).any() for g in gradients)
    ):
        raise ValueError("Worst-shape smoke did not produce a finite nonzero gradient")
    model.zero_grad(set_to_none=True)
    offset_parameter.grad = None
    result = {
        "batch": len(importance),
        "padded_candidates": inputs["position"].shape[1],
        "padded_history": inputs["history_padding"].shape[1],
        "loss": float(loss.detach()),
        "device": device,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()
        if device == "cuda"
        else None,
    }
    print(json.dumps({"memory_smoke": result}), flush=True)
    return result


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if state["epoch"] != 0 or state["model_params"]["layers"] not in (2, 4):
        raise ValueError("Need one of the pre-randomization depth pilot checkpoints")
    model = make_model(state).cuda()
    position_values = json.loads(args.position.read_text())
    if (
        len(position_values) != len(BOUNDS) + 1
        or not np.isfinite(position_values).all()
    ):
        raise ValueError("Need the common finite absolute-position offset table")
    position_bias = nn.Parameter(
        torch.tensor(position_values, dtype=torch.float32, device="cuda")
    )
    bounds = torch.tensor(BOUNDS, device="cuda")
    shape_check = memory_smoke(
        model,
        torch.load(args.memory_batch, weights_only=True, map_location="cpu"),
        position_bias,
        bounds,
        "cuda",
    )
    if shape_check["batch"] != BATCH:
        raise ValueError("Memory probe used a different batch size from the pilot")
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
        prior_table=args.prepared / "priors/item_priors.parquet",
        pin_memory=True,
    )
    weights = pl.read_parquet(args.weights)
    if (
        weights.height != stream.report["feeds"]
        or not weights["importance"].is_finite().all()
        or not weights["importance"].is_between(0.3, 3.2).all()
    ):
        raise ValueError("Invalid common feed weights")
    parameters = [*model.parameters(), position_bias]
    optimizer = torch.optim.AdamW(
        [{"params": model.parameters()}, {"params": [position_bias], "lr": 0.005}],
        lr=0.0001,
        weight_decay=0.01,
    )
    dtype = amp_dtype("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    initial_rng = rng_hash()
    steps, skipped, loss_sum, count = 0, 0, 0.0, 0
    started = time.monotonic()
    for batch, importance in stream.weighted_epoch(EPOCH_ORDER, weights):
        batch = move_batch(batch, "cuda")
        importance = importance.cuda(non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = production_loss(
            model, batch, importance, position_bias, bounds, "cuda", dtype
        )
        scale = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(parameters, 1.0)
        scaler.step(optimizer)
        scaler.update()
        skipped += int(scaler.get_scale() < scale)
        loss_sum += loss.item() * len(importance)
        count += len(importance)
        steps += 1
    if count != weights.height:
        raise ValueError("Continuation lost source feeds")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.save(
        {**state, "state_dict": model.state_dict(), "epoch": 0}, args.output / "warm.pt"
    )
    result = {
        "layers": state["model_params"]["layers"],
        "steps": steps,
        "skipped_scaler_steps": skipped,
        "counts": stream.last_epoch_counts,
        "listnet": loss_sum / count,
        "absolute_bias": position_bias.detach().tolist(),
        "initial_cuda_rng": initial_rng,
        "final_cuda_rng": rng_hash(),
        "ordered_feed_sha256": stream.stream_sha256,
        "weights_sha256": digest(args.weights),
        "position_sha256": digest(args.position),
        "checkpoint_sha256": digest(args.checkpoint),
        "memory_smoke": shape_check,
        "elapsed_s": time.monotonic() - started,
    }
    write_json(args.output / "production.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "checkpoint",
        "prepared",
        "raw",
        "output",
        "weights",
        "position",
        "memory-batch",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    train(parser.parse_args())
