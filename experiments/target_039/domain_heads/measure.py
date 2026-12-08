"""Compare same-capacity pooled and domain-specific ListNet outputs on cached r02 features."""

import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(HERE.parent / "observation_model")]

from experiments.neural_fulltrain_20261117.compare import (
    KEYS,
    checked_scores,
    ordinal,
    paired_bootstrap,
    per_feed_ndcg,
)
from neural_probe import FIT_END, TUNE_END, FeedLoss, fit, load_part, position_blocks

CACHE = Path("/tmp/avito-observation-neural-039")
R02 = Path("/tmp/avito-fulltrain/results/train-r02")
SEED = 666
BATCH = 64
EPOCHS = 2
LR = 0.03
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0001


class ResidualHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(128, 128),
            nn.GELU(),
            nn.LayerNorm(128),
            nn.Linear(128, 64),
            nn.GELU(),
        )
        self.output = nn.Linear(64, 2, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, hidden, randomized, *, domain_specific):
        proposals = self.output(self.body(hidden))
        if domain_specific:
            return torch.where(randomized, proposals[:, 1], proposals[:, 0])
        return proposals.sum(dim=1) / math.sqrt(2)


def normalize(matrix, mean, spread):
    matrix -= mean
    matrix /= spread
    np.clip(matrix, -8, 8, out=matrix)
    return matrix


def load(cache):
    source = [load_part(cache, f"production-{i}") for i in range(3)]
    production = pl.concat([frame for frame, _ in source])
    x_p = np.concatenate([values for _, values in source])
    if production["holdout"].any() or production["feed_id"].n_unique() != 2304:
        raise ValueError("Expected the three frozen production fit shards")
    raw_p = production["raw"].to_numpy()
    space = FeedLoss(production)
    scale = float(space.center(raw_p).std())
    nuisance = position_blocks(production, raw_p, scale)["offset"]
    _, position, source_fit = fit(
        production,
        np.empty((len(production), 0), dtype=np.float32),
        raw_p,
        nuisance=nuisance,
    )
    z_p = raw_p + nuisance @ position

    frame, hidden = load_part(cache, "validation")
    mask = frame["timestamp"].to_numpy() <= FIT_END
    target, evaluation = frame.filter(mask), frame.filter(~mask)
    if target["feed_id"].n_unique() != 7543 or evaluation["feed_id"].n_unique() != 6880:
        raise ValueError("Wrong randomized fit or hold coverage")
    if production["timestamp"].max() >= target["timestamp"].min():
        raise ValueError("Production fit must precede randomized fit")
    mean = x_p.mean(axis=0, dtype=np.float64).astype(np.float32)
    spread = x_p.std(axis=0, dtype=np.float64).astype(np.float32).clip(min=1e-5)
    x_r = np.asarray(hidden[mask], dtype=np.float32)
    x_eval = np.asarray(hidden[~mask], dtype=np.float32)
    data = pl.concat([production.select(frame.columns), target])
    groups = FeedLoss(data)
    source_fit.update(
        nuisance_terms=len(position),
        coefficient_l2=float(np.linalg.norm(position)),
        fit_feeds=2304,
        fit_candidates=len(production),
    )
    packed = {
        "hidden": np.concatenate(
            [normalize(x_p, mean, spread), normalize(x_r, mean, spread)]
        ),
        "fixed": np.r_[z_p, target["raw"].to_numpy()].astype(np.float32),
        "randomized": np.arange(len(data)) >= len(production),
        "target": groups.target,
        "counts": groups.counts,
        "starts": groups.starts,
    }
    return packed, evaluation, normalize(x_eval, mean, spread), source_fit


def listnet(logits, y, groups, count):
    maximum = logits.new_full((count,), -torch.inf).scatter_reduce_(
        0,
        groups,
        logits.detach(),
        reduce="amax",
    )
    centered = logits - maximum[groups]
    denom = logits.new_zeros((count,)).scatter_add_(0, groups, centered.exp())
    return (denom.log().sum() - torch.dot(y, centered)) / count


def train(model, pack, orders, domain_specific):
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LR,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
    )
    report = []
    for epoch, order in enumerate(orders, 1):
        steps, loss_total = 0, 0.0
        for start in range(0, len(order), BATCH):
            chosen = order[start : start + BATCH]
            sizes, indices = pack["counts"][chosen], pack["starts"][chosen]
            groups = np.repeat(np.arange(len(chosen)), sizes)
            batch_offset = np.repeat(np.r_[0, sizes.cumsum()[:-1]], sizes)
            rows = np.arange(len(groups)) + indices[groups] - batch_offset
            hidden, fixed, r, y = (
                torch.from_numpy(pack[key][rows])
                for key in ("hidden", "fixed", "randomized", "target")
            )
            delta = model(hidden, r, domain_specific=domain_specific)
            loss = listnet(fixed + delta, y, torch.from_numpy(groups), len(chosen))
            if steps == 0 and epoch == 1 and torch.count_nonzero(delta).item():
                raise ValueError("The starting residual must be identically zero")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            steps += 1
            loss_total += loss.item() * len(chosen)
        report.append({"epoch": epoch, "steps": steps, "loss": loss_total / len(order)})
        print(
            json.dumps({"domain_specific": domain_specific, **report[-1]}), flush=True
        )
    return report


@torch.inference_mode()
def evaluate_arm(model, x, raw, domain_specific):
    scores = np.empty(len(x), dtype=np.float32)
    model.eval()
    for start in range(0, len(x), 16384):
        end = min(start + 16384, len(x))
        r = torch.ones(end - start, dtype=torch.bool)
        residual = model(
            torch.from_numpy(x[start:end]), r, domain_specific=domain_specific
        )
        scores[start:end] = raw[start:end] + residual.numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Evaluation scores must be finite")
    return scores


def compare(frame, scores, ref):
    order = frame.select(KEYS).with_row_index("row").sort(KEYS)["row"].to_numpy()
    frame = frame[order].with_columns(
        pl.col(KEYS).cast(pl.Int64),
        (pl.col("timestamp") <= TUNE_END).alias("tuning"),
    )
    feed, item, y = (frame[k].to_numpy() for k in (*KEYS, "target"))
    original = checked_scores(ref / "ensemble-validation.parquet", frame, labels=True)
    ranks = {"r02": original["score"].to_numpy()}
    ranks.update({k: ordinal(feed, item, v[order]) for k, v in scores.items()})
    values = {name: per_feed_ndcg(feed, y, rank)[1] for name, rank in ranks.items()}
    feeds, starts = np.unique(feed, return_index=True)
    early = frame["tuning"].to_numpy()[starts]
    ids = frame["user_id"].to_numpy()[starts]
    users = np.where(ids > 0, ids, -feeds - 1)
    if (int(early.sum()), int((~early).sum())) != (2069, 4811):
        raise ValueError("Unexpected held-out wave sizes")
    contrasts = (
        ("domain", "pooled"),
        ("domain", "r02"),
        ("pooled", "r02"),
        ("domain", "archived_raw"),
        ("pooled", "archived_raw"),
    )
    return {
        wave: {
            "feeds": int(mask.sum()),
            "ndcg": {k: float(v[mask].mean()) for k, v in values.items()},
            "comparisons": {
                f"{a}_minus_{b}": paired_bootstrap(
                    (values[a] - values[b])[mask], users[mask]
                )
                for a, b in contrasts
            },
        }
        for wave, mask in (("tune", early), ("late", ~early))
    }


def run(cache, ref, output, threads):
    torch.set_num_threads(threads)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    data, eval_frame, eval_x, position = load(cache)
    rng = np.random.default_rng(SEED)
    orders = tuple(rng.permutation(len(data["counts"])) for _ in range(EPOCHS))
    order_hash = hashlib.sha256(np.concatenate(orders).tobytes()).hexdigest()
    anchor = ResidualHeads()
    scores = {"archived_raw": eval_frame["raw"].to_numpy()}
    arms = {}
    for name in ("pooled", "domain"):
        model = copy.deepcopy(anchor)
        arms[name] = train(model, data, orders, name == "domain")
        scores[name] = evaluate_arm(
            model, eval_x, scores["archived_raw"], name == "domain"
        )
    result = {
        "seed": SEED,
        "batch_feeds": BATCH,
        "epochs": EPOCHS,
        "optimizer": {
            "kind": "sgd",
            "lr": LR,
            "momentum": MOMENTUM,
            "weight_decay": WEIGHT_DECAY,
        },
        "randomized_fit_feeds": 7543,
        "production_fit_feeds": 2304,
        "parameters_each": sum(p.numel() for p in anchor.parameters()),
        "feed_permutations_sha256": order_hash,
        "position_offset": position,
        "arms": arms,
        "evaluation": compare(eval_frame, scores, ref),
    }
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--reference", type=Path, default=R02)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    run(args.cache, args.reference, args.output, args.threads)
