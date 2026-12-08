"""Fit the complete r02 ranker on fixed randomized data and update budgets."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from compare import KEYS, checked_scores, digest
from neural_data import FeedData
from neural_model import HistoryRanker, ranking_loss
from neural_prepare import write_json
from neural_train import FIT_END, loader, predictions

CONTROL, EXPANDED, SUFFIX = 7543, 12027, 2396
EXPAND_END = 1790254208
ARM_CUTOFFS = {"control": FIT_END, "expanded": EXPAND_END}
SEEDS = (666, 42)
STEPS, BATCH = 472, 32
BUDGET = STEPS * BATCH
RATE = 0.0001


def control_flags(meta):
    times = meta["timestamp"].to_numpy()
    original, expanded, suffix = (
        times <= FIT_END, times <= EXPAND_END, times > EXPAND_END,
    )
    ids = meta["feed_id"].to_numpy()
    sizes = tuple(int(mask.sum()) for mask in (original, expanded, suffix))
    if sizes != (CONTROL, EXPANDED, SUFFIX) or len(np.unique(ids)) != len(ids):
        raise ValueError(f"Wrong official chronological feed boundaries: {sizes}")
    return original, expanded, suffix


def make_plan(meta, arm, seed, steps=STEPS):
    original, expanded, suffix = control_flags(meta)
    fit = original if arm == "control" else expanded
    pool = np.flatnonzero(expanded)
    rng = np.random.default_rng(seed)
    budget = steps * BATCH
    remaining = budget
    visits, passes = [], []
    while remaining:
        universe = rng.permutation(pool)
        steps = universe[fit[universe]][:remaining]
        visits.append(steps)
        passes.append(len(steps))
        remaining -= len(steps)
    plan = np.concatenate(visits)
    if (
        len(plan) != budget or np.any(suffix[plan])
        or not np.array_equal(np.unique(plan), np.flatnonzero(fit))
    ):
        raise ValueError("Actual fit sequence does not cover exactly the permitted feed IDs")
    return plan, passes, np.flatnonzero(suffix)


def seed_sequence(seed, steps):
    return np.arange(1, 1 + steps, dtype=np.int64) + seed * 100_000


def tensor_hash(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def label_hash(frame):
    ordered = frame.sort(KEYS)
    return tensor_hash(ordered.select(*KEYS, "target").to_numpy())


def weights_hash(model):
    value = hashlib.sha256()
    for name, param in model.state_dict().items():
        value.update(name.encode() + b"\0")
        value.update(param.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


class ObservedFeeds:
    """Record actual indices fetched by the single-process stock loader."""

    def __init__(self, data):
        self.data = data
        self.ids = data.feeds["feed_id"].to_numpy()
        self.visited = []

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data[index]
        self.visited.append(int(self.ids[index]))
        return row


def run_updates(model, data, plan, seed, device, on_step=None):
    if not len(plan) or len(plan) % BATCH:
        raise ValueError("Each planned step must have a full batch")
    model.train()
    options = SimpleNamespace(batch_size=BATCH, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0.01)
    completed = 0

    def count_step(*_):
        nonlocal completed
        completed += 1

    tracker = optimizer.register_step_post_hook(count_step)
    common_rng = seed_sequence(seed, len(plan) // BATCH)
    audited = ObservedFeeds(data)
    successful, applied = [], []
    read_candidates, sum_loss = 0, 0.0
    before = weights_hash(model)
    started = time.monotonic()
    try:
        for index, batch_cpu in enumerate(loader(audited, plan, options, shuffle=False)):
            begin = index * BATCH
            if len(batch_cpu["target"]) != BATCH or "position" in batch_cpu:
                raise ValueError("Expected a complete randomized batch with hidden position")
            # Seed explicitly per step so different slate shapes cannot shift later
            # dropout seeds in the matched pair.
            torch.manual_seed(int(common_rng[index]))
            applied.append(torch.cuda.initial_seed() if device == "cuda" else torch.initial_seed())
            inputs = {key: tensor.to(device, non_blocking=True) for key, tensor in batch_cpu.items()}
            optimizer.zero_grad(set_to_none=True)
            scores = model(inputs)
            loss = ranking_loss(scores, inputs["target"], inputs["candidate_padding"], kind="listnet")
            if scores.dtype != torch.float32 or not torch.isfinite(loss):
                raise FloatingPointError("Expected finite FP32 ranking loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if completed != index + 1:
                raise ValueError("Optimizer hook did not observe the intended step")
            fetched = audited.visited[begin:begin+BATCH]
            if not np.array_equal(fetched, audited.ids[plan[begin:begin+BATCH]]):
                raise ValueError("The loader fetched a different sequence than the fixed fit plan")
            successful.extend(fetched)
            read_candidates += int((~batch_cpu["candidate_padding"]).sum())
            sum_loss += float(loss.detach())
            if completed % 118 == 0:
                print(json.dumps({"actual_steps": completed, "seen_feeds": len(successful), "mean_loss": sum_loss / completed}), flush=True)
            if on_step is not None:
                on_step(completed)
    finally:
        tracker.remove()
    after = weights_hash(model)
    final_rng = torch.cuda.get_rng_state() if device == "cuda" else torch.get_rng_state()
    if (
        completed != len(common_rng) or len(successful) != len(plan) or before == after
        or not np.array_equal(applied, common_rng)
    ):
        raise ValueError("Fixed update count or actual changed weights could not be verified")
    return {
        "planned_steps": len(common_rng), "actual_steps": completed, "observed_feeds": len(successful),
        "unique_fit_feeds": len(set(successful)), "ordered_feed_sha256": tensor_hash(successful),
        "planned_dropout_seed_sha256": tensor_hash(common_rng),
        "applied_dropout_seed_sha256": tensor_hash(applied),
        "final_dropout_rng_state_sha256": hashlib.sha256(final_rng.numpy().tobytes()).hexdigest(),
        "actual_lr": optimizer.param_groups[0]["lr"], "dtype": "float32", "actual_candidate_visits": read_candidates,
        "checkpoint_before_sha256": before, "checkpoint_after_sha256": after,
        "mean_listnet": sum_loss / completed, "elapsed_s": time.monotonic() - started,
    }


def load_anchor(path, seed):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if seed not in SEEDS or state["epoch"] != 0 or state["model_params"]["layers"] != 2:
        raise ValueError("Expected the original r02 production anchor in both arms")
    normalization = state["normalization"]
    if (
        normalization["features"] != state["feature_names"]
        or len(normalization["scale"]) != len(state["feature_names"])
        or len(normalization["mean"]) != len(state["feature_names"])
        or not np.isfinite(normalization["scale"]).all()
        or not np.isfinite(normalization["mean"]).all()
        or min(normalization["scale"]) <= 0
    ):
        raise ValueError("Archived normalization is invalid")
    model = HistoryRanker(**state["model_params"])
    model.load_state_dict(state["state_dict"], strict=True)
    return state, model


def prepare_data(prepared, state):
    data = FeedData(
        prepared / "val", history_limit=state["model_params"]["history_limit"],
        features=prepared / "features/val", feature_names=state["feature_names"],
        prior_table=prepared / "priors/item_priors.parquet",
    )
    data.set_normalization(state["normalization"])
    return data


def worker(args):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(args.seed)
    anchor, model = load_anchor(args.checkpoint, args.seed)
    model = model.to("cuda")
    data = prepare_data(args.prepared, anchor)
    plan, passes, suffix = make_plan(data.feeds, args.arm, args.seed)
    rows = np.concatenate([np.arange(data.offsets[i], data.offsets[i+1]) for i in suffix])
    held_labels = data.keys[rows].with_columns(
        pl.Series("target", data.targets.numpy()[rows], dtype=pl.Int8),
        pl.lit(False).alias("tuning"),
    )
    seal = label_hash(held_labels)
    args.output.mkdir(parents=True, exist_ok=False)
    fit = run_updates(model, data, plan, args.seed, "cuda")
    if fit["actual_steps"] != STEPS or fit["observed_feeds"] != BUDGET:
        raise ValueError("Unexpected real randomized training budget")
    visits = data.feeds[plan].select("feed_id", "timestamp").with_columns(
        pl.Series("step", np.repeat(np.arange(1, STEPS + 1, dtype=np.int32), BATCH))
    )
    visits.write_parquet(args.output / "fit-occurrences.parquet", compression="zstd")
    part = predictions(model, data, suffix, SimpleNamespace(device="cuda", batch_size=BATCH)).with_columns(
        pl.lit(False).alias("tuning")
    )
    if label_hash(part) != seal:
        raise ValueError("Heldout rows or labels changed after training")
    path = args.output / "validation_predictions.parquet"
    part.write_parquet(path, compression="zstd")
    expected = held_labels.with_columns(pl.col(KEYS).cast(pl.Int64)).sort(KEYS)
    checked_scores(path, expected=expected, labels=True)
    model_path = args.output / "model.pt"
    torch.save({**anchor, "state_dict": model.state_dict(), "completed_updates": STEPS}, model_path)
    result = {
        "state": "completed", "arm": args.arm, "seed": args.seed, "anchor_sha256": digest(args.checkpoint),
        "output_model_sha256": digest(model_path), "feed_pass_sizes": passes, **fit,
        "suffix_feeds": len(suffix), "suffix_candidates": len(held_labels), "suffix_label_sha256": seal,
        "validation_sha256": digest(path), "fit_occurrences_sha256": digest(args.output / "fit-occurrences.parquet"),
    }
    write_json(args.output / "run.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("prepared", "checkpoint", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--arm", choices=tuple(ARM_CUTOFFS), required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    worker(parser.parse_args())
