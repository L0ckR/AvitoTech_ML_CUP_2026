"""Train two fixed randomized epochs with or without a frozen backbone."""

import argparse
import hashlib
import json
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from compare import KEYS, checked_scores, digest
from evaluate import write_submission
from model import save_state
from neural_prepare import write_json
from neural_train import FIT_END, TUNE_END, amp_dtype, predictions
from resume import SEED, load_checkpoint
from train_interaction import BATCH, optimizer_for, prepare_feed, update_epoch
from train_joint import RandomizedStream

PARENTS = ("broad", "conditional")
MODES = ("full", "head")
EPOCHS = 2
NAMES = tuple(f"{parent}-{mode}" for parent in PARENTS for mode in MODES)


def freeze_backbone(model):
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(("head.", "interaction.")))


def configure_optimizer(model, mode):
    if mode == "head":
        freeze_backbone(model)
    elif mode != "full":
        raise ValueError(f"Unknown adaptation mode {mode!r}")
    optimizer = optimizer_for(model)
    for group in optimizer.param_groups:
        group["params"] = [p for p in group["params"] if p.requires_grad]
    if any(not group["params"] for group in optimizer.param_groups):
        raise ValueError("Adaptation should train both readout and interaction groups")
    return optimizer


def parameter_hash(model, prefixes, include):
    result = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if name.startswith(prefixes) == include:
            result.update(name.encode() + b"\0")
            result.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def predict_eval(model, data, indices, args):
    # Canonicalize the inference dispatch across modes. Stock predictions uses
    # inference_mode, so the temporary flags neither build a graph nor update weights.
    frozen = [p for p in model.parameters() if not p.requires_grad]
    for parameter in frozen:
        parameter.requires_grad_(True)
    try:
        return predictions(model, data, indices, args)
    finally:
        for parameter in frozen:
            parameter.requires_grad_(False)


def train_fixed(model, data, fit, device, mode, *, epochs=EPOCHS, on_score=None):
    optimizer = configure_optimizer(model, mode)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=0.00001)
    scaler = torch.amp.GradScaler(device, enabled=amp_dtype(device) == torch.float16)
    stream = RandomizedStream(data, fit, device, epochs=epochs, batch_size=BATCH)
    queue = iter(stream)
    head_ns = ("head.", "interaction.")
    backbone_before = parameter_hash(model, head_ns, False)
    head_before = parameter_hash(model, head_ns, True)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    torch.manual_seed(SEED)
    if device == "cuda":
        torch.cuda.manual_seed_all(SEED + 2000)
        rng = torch.cuda.get_rng_state
    else:
        torch.manual_seed(SEED + 2000)
        rng = torch.get_rng_state
    rng_start = hashlib.sha256(rng().numpy().tobytes()).hexdigest()
    if on_score is not None:
        on_score(0)
    chronology = []
    for epoch in range(1, 1 + epochs):
        phase = update_epoch(
            model, islice(queue, stream.steps_per_epoch), optimizer, scaler, device, "broad",
        )
        schedule.step()
        if phase["feeds"] != len(fit) or phase["steps"] != stream.steps_per_epoch:
            raise ValueError("Incomplete fixed randomized epoch")
        phase["epoch"] = epoch
        phase["cumulative_order_sha256"] = stream.order_hash.hexdigest()
        chronology.append(phase)
        print(json.dumps({"epoch": epoch, **phase}), flush=True)
        if on_score is not None:
            on_score(epoch)
    if next(queue, None) is not None or stream.rows != len(fit) * epochs:
        raise ValueError("Randomized stream has unmatched update budget")
    backbone_after = parameter_hash(model, head_ns, False)
    head_after = parameter_hash(model, head_ns, True)
    if (mode == "head" and backbone_after != backbone_before) or (mode == "full" and backbone_after == backbone_before):
        raise ValueError("Backbone training state differs from the assigned mode")
    if head_before == head_after:
        raise ValueError("Readout plus interaction weights did not update")
    return {
        "fit_feeds": len(fit), "fit_steps_per_epoch": stream.steps_per_epoch,
        "epochs": chronology, "randomized_order_sha256": stream.order_hash.hexdigest(),
        "randomized_rng_start": rng_start, "randomized_rng_end": hashlib.sha256(rng().numpy().tobytes()).hexdigest(),
        "trainable_parameters": trainable, "total_parameters": total,
        "backbone_sha256_before": backbone_before, "backbone_sha256_after": backbone_after,
        "heads_sha256_before": head_before, "heads_sha256_after": head_after,
    }


def worker(args):
    torch.set_num_threads(2)
    anchor_path = args.original / f"seed-{SEED}/pretrained.pt"
    anchor = torch.load(anchor_path, weights_only=True, map_location="cpu")
    checkpoint, model = load_checkpoint(args.checkpoint, anchor)
    device = "cuda"
    model.to(device)
    validation = prepare_feed(args.prepared, "val", checkpoint)
    timestamps = validation.feeds["timestamp"].to_numpy()
    fit, tune, late = (np.flatnonzero(mask) for mask in (
        timestamps <= FIT_END, (timestamps > FIT_END) & (timestamps <= TUNE_END), timestamps > TUNE_END,
    ))
    if (len(fit), len(tune), len(late)) != (7543, 2069, 4811):
        raise ValueError("Validation does not match the frozen chronological split")
    tune_feed = validation.feeds[tune].select("feed_id").with_columns(pl.lit(True).alias("tuning"))
    evaluation = SimpleNamespace(device=device, batch_size=BATCH)
    args.output.mkdir(parents=True, exist_ok=False)
    fingerprints = {}

    def validation_scores(epoch):
        frame = predict_eval(model, validation, np.r_[tune, late], evaluation).join(
            tune_feed, on="feed_id", how="left", validate="m:1",
        ).with_columns(pl.col("tuning").fill_null(False))
        path = args.output / f"validation-epoch-{epoch}.parquet"
        frame.write_parquet(path, compression="zstd")
        fingerprints[path.name] = digest(path)

    log = train_fixed(model, validation, fit, device, args.mode, on_score=validation_scores)
    if log["fit_steps_per_epoch"] != 236:
        raise ValueError("Expected 236 ListNet updates per randomized epoch")
    path = args.output / "model-epoch-2.pt"
    torch.save({**save_state(checkpoint, model), "epoch": EPOCHS}, path)
    fingerprints[path.name] = digest(path)
    del validation
    test = prepare_feed(args.prepared, "test", checkpoint)
    template = args.prepared / "sample_submission.parquet"
    path = args.output / "test-epoch-2.parquet"
    write_submission(predict_eval(model, test, np.arange(len(test)), evaluation), template, path)
    expected = pl.read_parquet(template, columns=KEYS).with_columns(pl.col(KEYS).cast(pl.Int64)).sort(KEYS)
    checked_scores(path, expected)
    fingerprints[path.name] = digest(path)
    result = {
        "state": "completed", "parent": args.parent, "mode": args.mode, "seed": SEED,
        "checkpoint_sha256": digest(args.checkpoint), "score_files": fingerprints, **log,
    }
    write_json(args.output / "run.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "prepared", "checkpoint", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--parent", choices=PARENTS, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    worker(parser.parse_args())
