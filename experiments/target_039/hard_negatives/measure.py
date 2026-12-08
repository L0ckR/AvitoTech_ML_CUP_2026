"""Select randomized-slate negatives with a fixed production scorer."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.terminal_mask.measure import (
    ANCHOR, FEATURES, SEED, VAL, batches_for, evaluate, load_data,
)
from neural_data import collate_feeds
from neural_model import HistoryRanker, ranking_loss
from neural_train import FIT_END

ARMS = ("full", "uniform", "hard")


def top_mask(values, eligible, count):
    order = values.masked_fill(~eligible, -torch.inf).argsort(dim=1, descending=True, stable=True)
    return (order.argsort(dim=1) < count[:, None]) & eligible


def select_negatives(anchor_scores, targets, padding, random_priority, correct_inclusion=False):
    negatives = (targets == 0) & ~padding
    negative_count = negatives.sum(dim=1)
    budget = ((negative_count + 2) // 3).clamp(max=24)
    priority_count = (budget + 1) // 2
    if correct_inclusion:
        # Preserve positive inclusion probability for the entire remainder.
        priority_count = torch.minimum(priority_count, (budget - 1).clamp_min(0))
    uniform = top_mask(random_priority, negatives, budget)
    priority = top_mask(anchor_scores, negatives, priority_count)
    rest = top_mask(random_priority, negatives & ~priority, budget - priority_count)
    hard = priority | rest
    if not torch.equal(uniform.sum(dim=1), budget) or not torch.equal(hard.sum(dim=1), budget):
        raise ValueError("The sampled arms must have equal per-feed negative budgets")
    selected = {"full": negatives, "uniform": uniform, "hard": hard}
    if not correct_inclusion:
        return selected, {}
    uniform_shift = (negative_count.clamp_min(1) / budget.clamp_min(1)).log()
    remainder_shift = ((negative_count - priority_count).clamp_min(1) /
                       (budget - priority_count).clamp_min(1)).log()
    shifts = {
        "uniform": uniform_shift[:, None] * uniform,
        "hard": remainder_shift[:, None] * (hard & ~priority),
    }
    return selected, shifts


class FrozenScorer:
    def __init__(self, model):
        self.model = model.requires_grad_(False).eval()
        self.input = None
        self.model.head.register_forward_pre_hook(self.capture_input)

    def capture_input(self, _, args):
        self.input = args[0]

    @torch.no_grad()
    def __call__(self, batch):
        self.input = None
        scores = self.model(batch)
        if self.input is None:
            raise ValueError("No frozen inputs to the scoring head")
        return self.input, scores


def fit(scorer, heads, data, plan, correct_inclusion):
    optimizers = {arm: torch.optim.AdamW(head.parameters(), lr=0.0001, weight_decay=0.01)
                  for arm, head in heads.items()}
    random_generator = torch.Generator().manual_seed(SEED)
    losses = {arm: [] for arm in ARMS}
    item_count = dict.fromkeys(ARMS, 0)
    probability_mass = dict.fromkeys(ARMS, 0.0)
    for step, indices in enumerate(plan):
        batch = collate_feeds([data[int(i)] for i in indices])
        hidden, anchor_scores = scorer(batch)
        target, padding = batch["target"], batch["candidate_padding"]
        priority = torch.rand(anchor_scores.shape, generator=random_generator)
        selected, shifts = select_negatives(anchor_scores, target, padding, priority, correct_inclusion)
        probability = torch.softmax(anchor_scores.masked_fill(padding, -torch.inf), dim=1)
        for arm, head in heads.items():
            optimizer = optimizers[arm]
            torch.manual_seed(SEED + step)
            optimizer.zero_grad(set_to_none=True)
            scores = head(hidden).squeeze(-1)
            if arm in shifts:
                scores = scores + shifts[arm]
            mask = padding | (selected["full"] & ~selected[arm])
            loss = ranking_loss(scores, target, mask, "listnet")
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite {arm} loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses[arm].append(float(loss.detach()))
            item_count[arm] += int(selected[arm].sum())
            probability_mass[arm] += float(probability[selected[arm]].sum())
        if (step + 1) % 64 == 0 or step + 1 == len(plan):
            print(json.dumps({"steps": step + 1, "total_steps": len(plan),
                              "mean_losses": {arm: float(np.mean(v)) for arm, v in losses.items()}}), flush=True)
    return {
        arm: {"steps": len(losses[arm]), "mean_loss": float(np.mean(losses[arm])),
              "negative_candidates": item_count[arm],
              "fraction_of_anchor_probability_on_negatives": probability_mass[arm] / probability_mass["full"]}
        for arm in ARMS
    }


@torch.no_grad()
def score(scorer, heads, data, indices, batch_size):
    histories = np.diff(data.history_offsets)[indices]
    sizes = np.diff(data.offsets)[indices]
    order = indices[np.lexsort((sizes, histories // 16))]
    score_map = {arm: np.full(len(data.keys), np.nan, dtype=np.float32) for arm in heads}
    for head in heads.values():
        head.eval()
    for start in range(0, len(order), batch_size):
        group = order[start:start + batch_size]
        rows = np.concatenate([np.arange(data.offsets[i], data.offsets[i + 1]) for i in group])
        batch = collate_feeds([data[int(i)] for i in group])
        hidden, _ = scorer(batch)
        for arm, head in heads.items():
            logits = head(hidden).squeeze(-1)[~batch["candidate_padding"]]
            score_map[arm][rows] = logits.numpy()
    result = {}
    frame = data.keys.with_columns(pl.Series("target", data.targets.numpy(), dtype=pl.Int8))
    for arm, scores in score_map.items():
        finite = np.isfinite(scores)
        if finite.sum() != sizes.sum():
            raise ValueError(f"Missing candidate predictions for {arm}")
        result[arm] = frame.filter(finite).with_columns(pl.Series("score", scores[finite])).sort("feed_id", "item_id")
    return result


def run(args):
    torch.set_num_threads(args.threads)
    started = time.monotonic()
    anchor = torch.load(ANCHOR, map_location="cpu", weights_only=True)
    if anchor["epoch"] != 0:
        raise ValueError("Expected the r02 checkpoint before randomized fitting")
    data = load_data(VAL, FEATURES, anchor)
    timestamps = data.feeds["timestamp"].to_numpy()
    training = np.flatnonzero(timestamps <= FIT_END)
    held = np.flatnonzero(timestamps > FIT_END)
    if (len(training), len(held)) != (7543, 6880):
        raise ValueError("Unexpected chronological splits")
    model = HistoryRanker(**anchor["model_params"])
    model.load_state_dict(anchor["state_dict"])
    heads = {arm: deepcopy(model.head).train() for arm in ARMS}
    scorer = FrozenScorer(model)
    plan = batches_for(data, training, args.batch_size, SEED)
    training_result = fit(scorer, heads, data, plan, args.correct_inclusion)
    predicted = score(scorer, heads, data, held, args.batch_size)
    comparisons = (
        ("hard", "uniform"), ("hard", "full"), ("uniform", "full"),
        ("blend_hard", "blend_uniform"), ("blend_hard", "blend_full"),
        ("preserve_sid_hard", "preserve_sid_uniform"), ("preserve_sid_hard", "preserve_sid_full"),
        ("preserve_sid_hard", "sid"), ("preserve_sid_full", "sid"),
    )
    return {
        "seed": SEED, "checkpoint_sha256": digest(ANCHOR), "batch_size": args.batch_size,
        "fit_feeds": len(training), "held_feeds": len(held),
        "inclusion_probability_correction": args.correct_inclusion,
        "training": training_result, "splits": evaluate(data, predicted, comparisons),
        "elapsed_seconds": time.monotonic() - started,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--correct-inclusion", action="store_true")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n")
