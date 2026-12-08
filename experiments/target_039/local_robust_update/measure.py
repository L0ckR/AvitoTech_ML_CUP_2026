"""Constrain randomized adaptation to directions with low production variation."""

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.target_039.learning_scale.measure import (
    CACHE,
    FEED_VISITS,
    FIT_END,
    R02,
    SEEDS,
    TUNE_END,
    FeedLoss,
    ResidualHeads,
    evaluate_arm,
    load_part,
    paired_bootstrap,
    reference,
    schedule,
    train,
)

WIDTH = 48


class ProjectedHeads(ResidualHeads):
    def __init__(self):
        super().__init__()
        self.body[0] = nn.Linear(WIDTH, 128)


def centered(x, group):
    mean = (
        np.add.reduceat(x, group.starts, axis=0, dtype=np.float64)
        / group.counts[:, None]
    ).astype(np.float32)
    return x - mean[group.groups]


def covariance(x, group):
    mass = np.sqrt(1.0 / (group.counts * len(group.counts)))
    scaled = x.astype(np.float64) * mass[group.groups, None]
    return scaled.T @ scaled


def inputs(cache):
    source = [load_part(cache, f"production-{i}") for i in range(3)]
    p_fit = pl.concat([frame for frame, _ in source])
    p_hidden = np.concatenate([z for _, z in source])
    p_held, p_other = load_part(cache, "production-3")
    r_all, r_cache = load_part(cache, "validation")
    mask = r_all["timestamp"].to_numpy() <= FIT_END
    r_fit, r_held = r_all.filter(mask), r_all.filter(~mask)
    if [f["feed_id"].n_unique() for f in (p_fit, p_held, r_fit, r_held)] != [
        2304,
        768,
        7543,
        6880,
    ]:
        raise ValueError("Frozen production or randomized split differs")
    if p_fit["holdout"].any() or not p_held["holdout"].all():
        raise ValueError("Production fit and held metadata differ")
    if p_fit["timestamp"].max() >= r_fit["timestamp"].min():
        raise ValueError("Expected production to precede randomized")
    groups = [FeedLoss(frame) for frame in (p_fit, p_held, r_fit, r_held)]
    a, b, c, d = (
        centered(v, group)
        for v, group in zip((p_hidden, p_other, r_cache[mask], r_cache[~mask]), groups)
    )
    cp, cr = covariance(a, groups[0]), covariance(c, groups[2])
    return p_held, r_fit, r_held, groups[1:], (b, c, d), cp, cr


def bases(cp, cr):
    eig_r, u_r = np.linalg.eigh(cr)
    well = eig_r > eig_r[-1] * 1e-6
    if well.sum() < WIDTH:
        raise ValueError("Too few positive generalized eigen directions")
    whiten = u_r[:, well] / np.sqrt(eig_r[well])
    whitened_p = whiten.T @ cp @ whiten
    eig_p, u_p = np.linalg.eigh(whitened_p)
    return whiten, u_p[:, :WIDTH], eig_p


def drift(group, raw, trained):
    residual = (trained - raw).astype(np.float64)
    average = np.add.reduceat(residual, group.starts) / group.counts
    energy = np.add.reduceat(residual**2, group.starts) / group.counts - average**2
    flips = [
        np.argmax(raw[start : start + n]) != np.argmax(trained[start : start + n])
        for start, n in zip(group.starts, group.counts)
    ]
    return {
        "within_feed_score_rms": float(np.sqrt(energy.mean())),
        "top1_changed": float(np.mean(flips)),
    }


def run(cache, reference_dir, output, threads):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    p_held, r_fit, r_held, groups, inputs_x, cp, cr = inputs(cache)
    whiten, favorable, eigen = bases(cp, cr)
    p_group, fit_group, r_group = groups
    p_x, fit_x, r_x = inputs_x
    p_raw, r_raw = p_held["raw"].to_numpy(), r_held["raw"].to_numpy()
    rank_score, r02, waves, users, _ = reference(r_held, reference_dir)
    visits = int(np.ceil(FEED_VISITS / len(fit_group.counts)))
    record, learned = {}, {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        initial = ProjectedHeads()
        rng = np.random.default_rng(seed)
        random, _ = np.linalg.qr(rng.standard_normal((whiten.shape[1], WIDTH)))
        cycle = np.asarray(
            [rng.permutation(len(fit_group.counts)) for _ in range(visits)]
        )
        orders = schedule(np.arange(len(fit_group.counts)), cycle)
        order_digest = hashlib.sha256(np.concatenate(orders).tobytes()).hexdigest()
        record[seed] = {"shuffle_sha256": order_digest, "arms": {}}
        learned[seed] = {}
        for name, basis in (("random", random), ("protected", favorable)):
            directions = whiten @ basis
            np.testing.assert_allclose(
                directions.T @ cr @ directions, np.eye(WIDTH), atol=1e-7, rtol=0
            )
            projection = directions.astype(np.float32)
            pack = {
                "hidden": fit_x @ projection,
                "fixed": r_fit["raw"].to_numpy(),
                "randomized": np.ones(len(r_fit), dtype=bool),
                "target": fit_group.target,
                "counts": fit_group.counts,
                "starts": fit_group.starts,
            }
            model = copy.deepcopy(initial)
            fit = train(model, pack, orders, False)
            ranked_p = evaluate_arm(model, p_x @ projection, p_raw, False)
            ranked_r = evaluate_arm(model, r_x @ projection, r_raw, False)
            learned[seed][name] = rank_score(ranked_r)
            changes_p = drift(p_group, p_raw, ranked_p)
            changes_r = drift(r_group, r_raw, ranked_r)
            stats = {
                "fit": fit,
                "production_projected_variance": float(
                    np.trace(directions.T @ cp @ directions) / WIDTH
                ),
                "production_held_drift": changes_p,
                "randomized_held_drift": changes_r,
                "drift_ratio_p_over_r": changes_p["within_feed_score_rms"]
                / changes_r["within_feed_score_rms"],
            }
            record[seed]["arms"][name] = stats
            print(json.dumps({"seed": seed, "arm": name, **stats}), flush=True)

    avg = {
        arm: np.mean([result[arm] for result in learned.values()], axis=0)
        for arm in ("random", "protected")
    }
    avg.update(r02=r02, production=rank_score(r_raw))
    contrasts = (
        ("protected", "random"),
        ("protected", "r02"),
        ("protected", "production"),
    )
    result = {
        "dimensions": WIDTH,
        "randomized_covariance_rank": whiten.shape[1],
        "low_production_eigenvalue_range": [float(eigen[0]), float(eigen[WIDTH - 1])],
        "training": record,
        "evaluation": {
            slice_name: {
                "feeds": int(mask.sum()),
                "ndcg": {arm: float(value[mask].mean()) for arm, value in avg.items()},
                "by_seed": {
                    seed: {
                        arm: float(value[mask].mean()) for arm, value in by_arm.items()
                    }
                    for seed, by_arm in learned.items()
                },
                "comparisons": {
                    f"{a}_minus_{b}": paired_bootstrap(
                        (avg[a] - avg[b])[mask], users[mask]
                    )
                    for a, b in contrasts
                },
            }
            for slice_name, mask in (
                ("tune", waves <= TUNE_END),
                ("late", waves > TUNE_END),
            )
        },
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
