"""Matched ListNet readout with a train-only position-by-latent nuisance term."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.sparse import hstack

from experiments.neural_fulltrain_20261117.compare import (
    KEYS, checked_scores, ordinal, paired_bootstrap, per_feed_ndcg,
)
from measure import DISTANCE, FIT_END, POSITION, SEED, TUNE_END, indicators, positions
from transfer import nuisance_design

SOURCE_HEAD_RIDGE = 0.005
SOURCE_NUISANCE_RIDGE = 0.001
TARGET_PRIOR_RIDGE = 0.01


def load_part(scratch, name):
    frame = pl.read_parquet(scratch / f"{name}.parquet")
    values = np.load(scratch / f"{name}.npy", allow_pickle=False, mmap_mode="r")
    if len(frame) != len(values) or values.shape[1] != 128:
        raise ValueError(f"Wrong hidden rows in {name}")
    return frame, values


class FeedLoss:
    def __init__(self, frame):
        keys = frame["feed_id"].to_numpy()
        starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
        self.starts = starts
        self.counts = np.diff(np.r_[starts, len(keys)])
        self.groups = np.repeat(np.arange(len(starts)), self.counts)
        if len(starts) != frame["feed_id"].n_unique():
            raise ValueError("Input must contain complete contiguous feeds")
        target = frame["target"].to_numpy().astype(np.float32)
        positives = np.add.reduceat(target, starts)
        if (positives < 1).any():
            raise ValueError("Expected positives in every curated feed")
        self.weight = np.float32(1 / len(starts))
        self.target = target / positives[self.groups]

    def loss_gradient(self, raw):
        centered = raw - np.maximum.reduceat(raw, self.starts)[self.groups]
        mass = np.exp(centered)
        divisor = np.add.reduceat(mass, self.starts)
        nll = (np.log(divisor) - np.add.reduceat(self.target * centered, self.starts)).mean(dtype=np.float64)
        gradient = (mass / divisor[self.groups] - self.target) * self.weight
        return nll, gradient

    def center(self, raw):
        mean = np.add.reduceat(raw, self.starts) / self.counts
        return (raw - mean[self.groups]).astype(np.float32)


def fit(frame, hidden, offset, *, nuisance=None, prior=None):
    width = hidden.shape[1]
    nuisance_width = nuisance.shape[1] if nuisance is not None else 0
    target = FeedLoss(frame)
    center = np.zeros(width + nuisance_width)
    if prior is not None:
        center[:width] = prior
    penalty = np.r_[
        np.full(width, TARGET_PRIOR_RIDGE if prior is not None else SOURCE_HEAD_RIDGE),
        np.full(nuisance_width, SOURCE_NUISANCE_RIDGE),
    ]
    inverse_scale = np.ones_like(center)
    if nuisance is not None:
        column_energy = np.asarray(nuisance.power(2).mean(axis=0)).ravel()
        inverse_scale[width:] = (column_energy + SOURCE_NUISANCE_RIDGE) ** -0.5

    def objective(scaled):
        w = center + scaled * inverse_scale
        latent = offset + hidden @ w[:width].astype(np.float32)
        if nuisance is not None:
            latent += nuisance @ w[width:].astype(np.float32)
        loss, gradient = target.loss_gradient(latent)
        derivative = hidden.T @ gradient
        if nuisance is not None:
            derivative = np.r_[derivative, nuisance.T @ gradient]
        displacement = w - center
        correction = penalty * displacement
        return loss + 0.5 * (displacement @ correction), (
            derivative.astype(np.float64) + correction
        ) * inverse_scale

    optimum = minimize(
        objective, np.zeros_like(center), method="L-BFGS-B", jac=True,
        options={"maxiter": 380, "gtol": 2e-6, "ftol": 1e-10},
    )
    maximum_grad = float(abs(optimum.jac / inverse_scale).max())
    if not optimum.success and maximum_grad > 1e-4:
        raise RuntimeError(f"Frozen readout optimizer did not converge: {optimum.message} ({maximum_grad:g})")
    w = center + optimum.x * inverse_scale
    return w[:width].astype(np.float32), w[width:].astype(np.float32), {
        "iterations": int(optimum.nit), "evaluations": int(optimum.nfev),
        "gradient_max_abs": maximum_grad,
    }


def position_blocks(frame, archived, raw_scale):
    base = nuisance_design(frame)
    _, absolute, tail = positions(frame)
    tail_width = len(DISTANCE) + 1
    regime = (frame["max_pos"].to_numpy() >= 30).astype(np.int32)
    q = np.clip(FeedLoss(frame).center(archived) / raw_scale, -5, 5)
    interaction = (
        indicators(absolute, len(POSITION) + 1, q),
        indicators(regime * tail_width + tail, 2 * tail_width, q),
    )
    return {
        "offset": hstack(base, format="csr"),
        "latent_interaction": hstack((*base, *interaction), format="csr"),
    }


def ndcg_report(reference, frame, raw, scores):
    order = frame.select(KEYS).with_row_index("row").sort(KEYS)["row"].to_numpy()
    frame = frame[order].with_columns(pl.col(KEYS).cast(pl.Int64),
        (pl.col("timestamp") <= TUNE_END).alias("tuning"))
    feed, item, y = (frame[k].to_numpy() for k in (*KEYS, "target"))
    r02 = checked_scores(reference / "ensemble-validation.parquet", frame, labels=True)["score"].to_numpy()
    roots, first = np.unique(feed, return_index=True)
    user = frame["user_id"].to_numpy()[first]
    users = np.where(user > 0, user, -roots - 1)
    tune = frame["tuning"].to_numpy()[first]
    if (int(tune.sum()), int((~tune).sum())) != (2069, 4811):
        raise ValueError("Wrong chronological validation slice sizes")
    metrics = {"r02": per_feed_ndcg(feed, y, r02)[1]}
    for name, score in {"archived_raw": raw, **scores}.items():
        score = ordinal(feed, item, score[order])
        metrics[f"{name}_single"] = per_feed_ndcg(feed, y, score)[1]
        mix = ordinal(feed, item, r02 * 0.75 + score * 0.25)
        metrics[f"{name}_blend25"] = per_feed_ndcg(feed, y, mix)[1]
    contrasts = (
        ("adapted_latent_interaction_blend25", "adapted_offset_blend25"),
        ("adapted_latent_interaction_single", "adapted_offset_single"),
        ("adapted_latent_interaction_blend25", "r02"),
        ("adapted_offset_blend25", "r02"),
        ("source_latent_interaction_single", "source_offset_single"),
    )
    return {
        label: {"means": {name: float(row[mask].mean()) for name, row in metrics.items()},
                "contrasts": {f"{arm}_vs_{base}": paired_bootstrap(
                    (metrics[arm] - metrics[base])[mask], users[mask], count=5000, seed=SEED,
                ) for arm, base in contrasts}}
        for label, mask in (("tuning", tune), ("late", ~tune))
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--r02", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("neural-results.json"))
    parser.add_argument("--parameters", type=Path)
    args = parser.parse_args()
    beginning = time.monotonic()
    manifest = json.loads((args.scratch / "manifest.json").read_text())
    source = [load_part(args.scratch, name) for name in manifest if name.startswith("production-")]
    frames = pl.concat([frame for frame, _ in source])
    values = np.concatenate([hidden for _, hidden in source], axis=0)
    held = frames["holdout"].to_numpy()
    source_fit, source_held = frames.filter(~held), frames.filter(held)
    normalized_fit = values[~held]
    center = normalized_fit.mean(0, dtype=np.float64).astype(np.float32)
    spread = normalized_fit.std(0, dtype=np.float64).astype(np.float32).clip(1e-5)
    del frames, values, source
    normalized_fit -= center
    normalized_fit /= spread
    np.clip(normalized_fit, -8, 8, out=normalized_fit)
    held_hidden = np.array(load_part(args.scratch, "production-3")[1], dtype=np.float32)
    held_hidden -= center
    held_hidden /= spread
    np.clip(held_hidden, -8, 8, out=held_hidden)

    raw_fit = source_fit["raw"].to_numpy()
    raw_held = source_held["raw"].to_numpy()
    source_scale = float(FeedLoss(source_fit).center(raw_fit).std())
    source_design = position_blocks(source_fit, raw_fit, source_scale)
    held_design = position_blocks(source_held, raw_held, source_scale)
    validation, all_hidden = load_part(args.scratch, "validation")
    randomized = validation["timestamp"].to_numpy() <= FIT_END
    target_fit, evaluation = validation.filter(randomized), validation.filter(~randomized)
    if target_fit["feed_id"].n_unique() != 7543:
        raise ValueError("Wrong randomized fit coverage")
    target_x = np.asarray(all_hidden[randomized], dtype=np.float32)
    test_x = np.asarray(all_hidden[~randomized], dtype=np.float32)
    del all_hidden
    for matrix in (target_x, test_x):
        matrix -= center
        matrix /= spread
        np.clip(matrix, -8, 8, out=matrix)

    reports, scores, parameters = {}, {}, {}
    for arm in source_design:
        print(json.dumps({"fitting": arm, "phase": "production"}), flush=True)
        latent, nuisance, source_report = fit(source_fit, normalized_fit, raw_fit, nuisance=source_design[arm])
        held_logits = raw_held + held_hidden @ latent + held_design[arm] @ nuisance
        held_loss = FeedLoss(source_held).loss_gradient(held_logits)[0]
        scores[f"source_{arm}"] = evaluation["raw"].to_numpy() + test_x @ latent
        print(json.dumps({"fitting": arm, "phase": "randomized", "held_production_listnet": held_loss}), flush=True)
        adapted, _, target_report = fit(target_fit, target_x, target_fit["raw"].to_numpy(), prior=latent)
        scores[f"adapted_{arm}"] = evaluation["raw"].to_numpy() + test_x @ adapted
        if args.parameters is not None:
            parameters[arm] = {"source": latent.tolist(), "adapted": adapted.tolist(), "nuisance": nuisance.tolist()}
        reports[arm] = {
            "held_production_listnet": held_loss, "production_fit": source_report, "randomized_fit": target_report,
            "nuisance_width": source_design[arm].shape[1], "latent_update_norm": float(np.linalg.norm(latent)),
        }
    report = {
        "extraction": manifest, "source_fit_feeds": source_fit["feed_id"].n_unique(),
        "source_fit_candidates": len(source_fit), "randomized_fit_feeds": 7543, "arms": reports,
        "evaluation": ndcg_report(args.r02, evaluation, evaluation["raw"].to_numpy(), scores),
        "readout_seconds": time.monotonic() - beginning,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.parameters is not None:
        args.parameters.write_text(json.dumps({
            "anchor_sha256": manifest["anchor_sha256"], "source_scale": source_scale,
            "center": center.tolist(), "spread": spread.tolist(), "arms": parameters,
        }, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
