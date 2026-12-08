"""Probe listwise head objectives with an efficient exact gradient for soft ranks."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(HERE.parent / "observation_model")]
from neural_probe import FeedLoss, load_part
from experiments.target_039.replay_pair import (
    MAIN, KEYS, checked_validation, independent_ensemble, metrics_for, raw_validation, record,
)
from experiments.neural_fulltrain_20261117.compare import ordinal

TEMPERATURE = 0.7
RIDGE = 0.01
FIT_END = 1790110848
VAL = Path("/tmp/avito-model-plan/real_val/impressions")
CACHE = Path("/tmp/avito-observation-neural-039")


class SoftObjectives:
    def __init__(self, frame):
        self.data = FeedLoss(frame)
        self.positive = np.flatnonzero(frame["target"].to_numpy() > 0)
        self.positive_group = self.data.groups[self.positive]
        self.size = len(frame)
        group = self.data.groups
        starts = self.data.starts
        counts = self.data.counts
        ideal_n = np.bincount(self.positive_group, minlength=len(counts))
        gains = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(2, ideal_n.max() + 2)))]
        self.gain = self.data.weight / gains[ideal_n[self.positive_group]]

        lengths = counts[self.positive_group] - 1
        self.pos_index = np.repeat(np.arange(len(self.positive)), lengths)
        self.pos_row = self.positive[self.pos_index]
        first = starts[self.positive_group]
        before = np.r_[0, lengths.cumsum()[:-1]]
        candidate = np.repeat(first - before, lengths) + np.arange(lengths.sum())
        self.other_row = candidate + (candidate >= self.pos_row)
        if not (group[self.pos_row] == group[self.other_row]).all():
            raise ValueError("The soft rank calculation crossed feed boundaries")

    def soft_rank(self, score):
        prob = expit((score[self.other_row] - score[self.pos_row]) / TEMPERATURE)
        rank_plus_one = 2 + np.bincount(self.pos_index, weights=prob, minlength=len(self.positive))
        log_rank = np.log(rank_plus_one)
        target = self.gain * np.log(2.)
        loss = -np.sum(target / log_rank)
        factor = target / (rank_plus_one * log_rank ** 2)
        effect = (prob * (1 - prob) / TEMPERATURE) * factor[self.pos_index]
        gradient = np.bincount(self.other_row, effect, minlength=self.size) - np.bincount(self.pos_row, effect, minlength=self.size)
        return loss, gradient.astype(np.float32)

    def top_mass(self, score):
        score = score / TEMPERATURE
        groups = self.data.groups
        starts = self.data.starts
        maximum = np.maximum.reduceat(score, starts)
        exponential = np.exp(score - maximum[groups])
        normalization = np.add.reduceat(exponential, starts)

        peak = np.full(len(starts), -np.inf, dtype=score.dtype)
        np.maximum.at(peak, self.positive_group, score[self.positive])
        positive = np.exp(score[self.positive] - peak[self.positive_group])
        top = np.bincount(self.positive_group, positive, minlength=len(starts))
        loss = ((maximum - peak) + (np.log(normalization) - np.log(top))).mean(dtype=np.float64)
        derivative = exponential / normalization[groups]
        derivative[self.positive] -= positive / top[self.positive_group]
        return loss, derivative.astype(np.float32) * (self.data.weight / TEMPERATURE)


def fit_model(objectives, vectors, initial, name):
    fit = objectives.data.loss_gradient
    alternatives = {"soft_rank": objectives.soft_rank, "top_mass": objectives.top_mass}
    if name == "listnet":
        scale = 1.
    else:
        base_grad = vectors.T @ fit(initial)[1]
        extra_grad = vectors.T @ alternatives[name](initial)[1]
        scale = float(np.linalg.norm(base_grad) / np.linalg.norm(extra_grad))

    def value(weight):
        raw = initial + vectors @ weight.astype(np.float32)
        loss, gradient = fit(raw)
        if name != "listnet":
            cost, slope = alternatives[name](raw)
            loss = 0.5 * (loss + scale * cost)
            gradient = 0.5 * (gradient + scale * slope)
        return loss + 0.5 * RIDGE * (weight @ weight), vectors.T @ gradient + RIDGE * weight

    result = minimize(value, np.zeros(vectors.shape[1]), jac=True, method="L-BFGS-B",
                      options={"maxiter": 220, "ftol": 1e-9, "gtol": 2e-6})
    grad = float(np.abs(result.jac).max())
    if not result.success and grad > 1e-4:
        raise ValueError(f"{name} failed to fit: {result.message}")
    return result.x.astype(np.float32), {"iterations": result.nit, "normalization": scale, "gradient_max": grad}


def run(output):
    frame, hidden = load_part(CACHE, "validation")
    fit_mask = frame["timestamp"].to_numpy() <= FIT_END
    train, evaluation = frame.filter(fit_mask), frame.filter(~fit_mask)
    x = hidden[fit_mask]
    order = evaluation.select(KEYS).with_row_index("row").sort(KEYS)["row"].to_numpy()
    v = hidden[~fit_mask][order]
    evaluation = evaluation[order]
    center = x.mean(0, dtype=np.float64).astype(np.float32)
    sd = x.std(0, dtype=np.float64).astype(np.float32).clip(min=1e-5)
    for array in (x, v):
        array -= center
        array /= sd
        np.clip(array, -8, 8, out=array)
    del hidden

    expected, meta = raw_validation(VAL)
    if not expected.select(*KEYS, "target").equals(evaluation.select(pl.col(KEYS).cast(pl.Int64), "target")):
        raise ValueError("Official validation keys or targets changed")
    feed, item, target = (expected[col].to_numpy() for col in (*KEYS, "target"))
    models = [checked_validation(MAIN / f"seed-{seed}/validation_predictions.parquet", expected) for seed in (666, 42, 2026)]
    baseline = independent_ensemble(models)
    summed = sum(ordinal(feed, item, m["score"].to_numpy()) for m in models)
    sizes = expected.group_by("feed_id").len().sort("feed_id")["len"].to_numpy()
    rank = {"r02": baseline}
    objective = SoftObjectives(train)
    training = {}
    for arm in ("listnet", "soft_rank", "top_mass"):
        weight, training[arm] = fit_model(objective, x, train["raw"].to_numpy(), arm)
        score = ordinal(feed, item, evaluation["raw"].to_numpy() + v @ weight)
        rank[arm] = score
        rank[f"{arm}_blend25"] = ordinal(feed, item, summed + score)
        print(json.dumps({"fitted": arm, **training[arm]}), flush=True)
    max_rank = np.repeat(sizes, sizes)
    metrics = meta.with_columns(*(pl.Series(k, metrics_for(meta, expected, value)) for k,value in rank.items()))
    top = metrics.select("feed_id", "tuning", "user_cluster").with_columns(
        *(pl.Series(k, target[value == max_rank]) for k,value in rank.items()))
    contrasts = [(f"{arm}{m}", f"listnet{m}") for arm in ("soft_rank", "top_mass") for m in ("", "_blend25")]
    contrasts += [(f"{arm}_blend25", "r02") for arm in training]
    report = {}
    for name, flag in (("tuning",True),("late",False)):
        ndcg = metrics.filter(pl.col("tuning") == flag)
        head = top.filter(pl.col("tuning") == flag)
        report[name] = {"ndcg": {f"{a}_vs_{b}": record(ndcg,b,a) for a,b in contrasts},
                        "top1": {f"{a}_vs_{b}": record(head,b,a) for a,b in contrasts}}
    output.write_text(json.dumps({"training": training, "fit_feeds": train["feed_id"].n_unique(), "temperature": TEMPERATURE,
                                 "positive_pairs": len(objective.other_row), "results": report}, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    run(cli.parse_args().output)
