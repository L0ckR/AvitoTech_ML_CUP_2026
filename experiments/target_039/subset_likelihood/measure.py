"""Compare ListNet with exact unordered positive-set likelihood in r02."""

import argparse
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.terminal_mask.measure import (
    ABSOLUTE_BOUNDS, ANCHOR, FEATURES, SEED, VAL, batches_for, evaluate,
    load_data, load_production, score,
)
from neural_data import collate_feeds
from neural_model import HistoryRanker, ranking_loss
from neural_train import FIT_END


def subset_loss(logits, targets, padding):
    """Negative log probability of the observed positive set, at its cardinality."""
    logits = logits.float()
    positives = (targets > 0) & ~padding
    count = positives.sum(dim=-1)
    # The finite value also keeps derivatives finite at impossible prefix states.
    impossible = -1e5
    maximum = logits.masked_fill(padding, impossible).amax(dim=-1, keepdim=True)
    scores = (logits - maximum.detach()).masked_fill(padding, impossible)

    # At size k, prefix[j] sums over k-subsets of the first j+1 candidates.
    # Summing by the last member adds each unordered subset exactly once.
    prefix = torch.logcumsumexp(scores, dim=-1)
    partitions = [torch.zeros_like(count, dtype=logits.dtype), prefix[:, -1]]
    for _ in range(2, int(count.max()) + 1):
        preceding = torch.nn.functional.pad(prefix[:, :-1], (1, 0), value=impossible)
        prefix = torch.logcumsumexp(scores + preceding, dim=-1)
        partitions.append(prefix[:, -1])
    log_partition = torch.stack(partitions, dim=1).gather(1, count[:, None]).squeeze(1)
    observed = scores.masked_fill(~positives, 0).sum(dim=-1)
    informative = (count > 0) & (count < (~padding).sum(dim=-1))
    loss = ((log_partition - observed) / count.clamp_min(1)).masked_fill(~informative, 0)
    return loss.sum() / (count > 0).sum().clamp_min(1)


def cardinalities(data, indices):
    sizes = np.diff(data.offsets)[indices]
    targets = data.targets.numpy() > 0
    starts = data.offsets[indices]
    cumulative = np.r_[0, targets.cumsum(dtype=np.int64)]
    counts = cumulative[starts + sizes] - cumulative[starts]
    return {
        "candidates": int(sizes.sum()), "positives": int(counts.sum()),
        "without_positives": int((counts == 0).sum()),
        "with_multiple_positives": int((counts > 1).sum()),
        "maximum_positives_per_feed": int(counts.max()),
    }


def fit(model, data, plan, arm, position_bias, stage):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.01)
    bounds = torch.tensor(ABSOLUTE_BOUNDS)
    losses = []
    model.train()
    for step, indices in enumerate(plan):
        batch = collate_feeds([data[int(i)] for i in indices])
        torch.manual_seed(SEED + stage * 100_000 + step)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(batch)
        if position_bias is not None:
            buckets = torch.bucketize(batch["position"].contiguous(), bounds)
            prediction = prediction + position_bias[buckets]
        target = batch["target"]
        padding = batch["candidate_padding"]
        if arm == "subset":
            loss = subset_loss(prediction, target, padding)
        else:
            loss = ranking_loss(prediction, target, padding, "listnet")
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite {arm} loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 32 == 0 or step + 1 == len(plan):
            print(json.dumps({"arm": arm, "stage": stage, "steps": step + 1,
                              "total_steps": len(plan), "mean_loss": np.mean(losses)}), flush=True)
    return {"steps": len(losses), "mean_loss": float(np.mean(losses))}


def run(args):
    torch.set_num_threads(args.threads)
    started = time.monotonic()
    anchor = torch.load(ANCHOR, map_location="cpu", weights_only=True)
    state = json.loads(ANCHOR.with_name("run.json").read_text())["pretraining"]
    if anchor["epoch"] != 0 or list(ABSOLUTE_BOUNDS) != state["position_upper_bounds"]:
        raise ValueError("Expected the original production anchor and position model")
    position_bias = torch.tensor(state["position_bias"])
    with TemporaryDirectory(prefix="avito-subset-likelihood-") as scratch:
        production, shards = load_production(anchor, Path(scratch), args.feeds_per_part)
    val = load_data(VAL, FEATURES, anchor)
    timestamps = val.feeds["timestamp"].to_numpy()
    if production.feeds["timestamp"].max() >= timestamps.min():
        raise ValueError("Production must precede randomized data")
    earlier = np.flatnonzero(timestamps <= FIT_END)
    held = np.flatnonzero(timestamps > FIT_END)
    if (len(earlier), len(held)) != (7543, 6880):
        raise ValueError("Unexpected chronological splits")
    randomized = np.random.default_rng(SEED).choice(earlier, args.randomized_feeds, replace=False)
    production_ids = np.arange(len(production))
    samples = {
        "production": {"feeds": len(production), **cardinalities(production, production_ids)},
        "randomized": {"feeds": len(randomized), **cardinalities(val, randomized)},
        "held": {"feeds": len(held), **cardinalities(val, held)},
    }
    print(json.dumps(samples), flush=True)
    production_plan = batches_for(production, production_ids, args.batch_size, SEED)
    randomized_plan = batches_for(val, randomized, args.batch_size, SEED + 1)

    predicted, training = {}, {}
    for arm in ("listnet", "subset"):
        model = HistoryRanker(**anchor["model_params"])
        model.load_state_dict(anchor["state_dict"])
        training[arm] = {
            "production": fit(model, production, production_plan, arm, position_bias, stage=0),
            "randomized": fit(model, val, randomized_plan, arm, None, stage=1),
        }
        predicted[arm] = score(model, val, held, args.batch_size)
        print(json.dumps({"arm": arm, "scored_candidates": len(predicted[arm])}), flush=True)

    comparisons = (
        ("subset", "listnet"),
        ("blend_subset", "blend_listnet"),
        ("preserve_sid_subset", "preserve_sid_listnet"),
        ("preserve_sid_subset", "sid"),
        ("preserve_sid_listnet", "sid"),
        ("subset", "r02"),
    )
    return {
        "seed": SEED, "checkpoint_sha256": digest(ANCHOR), "production_shards": shards,
        "samples": samples, "training": training, "batch_size": args.batch_size,
        "splits": evaluate(val, predicted, comparisons),
        "elapsed_seconds": time.monotonic() - started,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feeds-per-part", type=int, default=1024)
    parser.add_argument("--randomized-feeds", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    report = run(args)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
