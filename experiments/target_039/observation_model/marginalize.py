"""Compare direct and position-marginalized inference on frozen randomized validation."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import brentq
from scipy.sparse import hstack
from scipy.special import expit

from experiments.neural_fulltrain_20261117.compare import KEYS, checked_scores, ordinal, paired_bootstrap, per_feed_ndcg
from measure import DISTANCE, FIT_END, POSITION, SEED, TUNE_END, positions
from neural_probe import load_part
from transfer import nuisance_design


def feed_geometry(frame, score):
    feeds = frame["feed_id"].to_numpy()
    starts = np.r_[0, np.flatnonzero(feeds[1:] != feeds[:-1]) + 1]
    if len(starts) != frame["feed_id"].n_unique():
        raise ValueError("Expected contiguous feed rows")
    sizes = np.diff(np.r_[starts, len(frame)])
    center = np.add.reduceat(score.astype(np.float64), starts) / sizes
    return np.repeat(sizes, sizes), score - np.repeat(center, sizes)


def components(size, nuisance):
    slots = np.arange(min(size - 1, 300) + 1, dtype=np.int32)
    frame = pl.DataFrame({
        "feed_size": np.full(len(slots), size), "pos": slots,
        "max_pos": np.full(len(slots), slots[-1]),
    })
    design = hstack(nuisance_design(frame), format="csr")
    base_width = design.shape[1]
    intercept = design @ nuisance[:base_width]
    # ListNet supplies relative scores within a feed. Center the nuisance offsets
    # over the hypothetical slot distribution before applying the sigmoid link.
    intercept = intercept.astype(np.float64) - intercept.mean(dtype=np.float64)
    slope = np.zeros_like(intercept)
    if len(nuisance) != base_width:
        _, absolute, tail = positions(frame)
        tail_width = len(DISTANCE) + 1
        abs_width = len(POSITION) + 1
        switch = int(slots[-1] >= 30)
        if len(nuisance) != base_width + abs_width + 2 * tail_width:
            raise ValueError("Unexpected trained nuisance width")
        slope = nuisance[base_width + absolute] + nuisance[
            base_width + abs_width + switch * tail_width + tail
        ]
    unique, counts = np.unique(np.column_stack((intercept, slope)), axis=0, return_counts=True)
    return unique[:, 0], unique[:, 1], counts / len(slots)


def prepare_marginal(frame, latent, nuisance, raw_scale):
    sizes, centered = feed_geometry(frame, latent)
    _, archival = feed_geometry(frame, frame["raw"].to_numpy())
    reference = (archival / raw_scale).clip(-5, 5)
    grouped = []
    for size in np.unique(sizes):
        rows = np.flatnonzero(sizes == size)
        offsets, slopes, weights = components(int(size), nuisance)
        terms = centered[rows, None] + offsets + reference[rows, None] * slopes
        grouped.append((rows, terms, weights))
    return grouped


def probabilities(grouped, prior, count):
    result = np.empty(count, dtype=np.float64)
    for rows, terms, weights in grouped:
        result[rows] = expit(terms + prior) @ weights
    return result


def score_folds(frame, reference, policies):
    index = frame.select(KEYS).with_row_index("row").sort(KEYS)["row"].to_numpy()
    frame = frame[index].with_columns(pl.col(KEYS).cast(pl.Int64),
        (pl.col("timestamp") <= TUNE_END).alias("tuning"))
    feed, item, y = (frame[k].to_numpy() for k in (*KEYS, "target"))
    r02 = checked_scores(reference / "ensemble-validation.parquet", frame, labels=True)["score"].to_numpy()
    ids, starts = np.unique(feed, return_index=True)
    user = frame["user_id"].to_numpy()[starts]
    units = np.where(user > 0, user, -1 - ids)
    tune = frame["tuning"].to_numpy()[starts]
    if (int(tune.sum()), int((~tune).sum())) != (2069, 4811):
        raise ValueError("Unexpected fixed validation split")
    ranks = {key: ordinal(feed, item, score[index]) for key, score in policies.items()}
    metrics = {"r02": per_feed_ndcg(feed, y, r02)[1]}
    for key, score in ranks.items():
        metrics[key] = per_feed_ndcg(feed, y, score)[1]
        combined = ordinal(feed, item, r02 * 0.75 + score * 0.25)
        metrics[f"{key}_blend25"] = per_feed_ndcg(feed, y, combined)[1]

    contrasts = (
        ("adapted_interaction_marginal_blend25", "adapted_interaction_direct_blend25"),
        ("adapted_interaction_marginal", "adapted_interaction_direct"),
        ("adapted_interaction_marginal_blend25", "adapted_offset_direct_blend25"),
        ("adapted_interaction_marginal_blend25", "r02"),
        ("source_interaction_marginal", "source_interaction_direct"),
    )
    for phase in ("source", "adapted"):
        np.testing.assert_array_equal(ranks[f"{phase}_offset_marginal"], ranks[f"{phase}_offset_direct"])
    changes = {}
    for phase in ("source", "adapted"):
        switched = ranks[f"{phase}_interaction_marginal"] != ranks[f"{phase}_interaction_direct"]
        changes[phase] = {
            "candidate_ranks_changed": int(switched.sum()),
            "feeds_with_rank_change": int(np.unique(feed[switched]).size),
        }
    summary = {
        label: {
            "means": {key: float(value[mask].mean()) for key, value in metrics.items()},
            "paired": {f"{a}_vs_{b}": paired_bootstrap((metrics[a] - metrics[b])[mask], units[mask], count=5000, seed=SEED)
                       for a, b in contrasts},
        } for label, mask in (("tuning", tune), ("late", ~tune))
    }
    return summary, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--parameters", type=Path, required=True)
    parser.add_argument("--r02", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("marginal-results.json"))
    args = parser.parse_args()
    start = time.monotonic()
    manifest = json.loads((args.scratch / "manifest.json").read_text())
    params = json.loads(args.parameters.read_text())
    if params["anchor_sha256"] != manifest["anchor_sha256"] or params["source_scale"] <= 0:
        raise ValueError("Wrong observation probe parameters")
    validation, all_hidden = load_part(args.scratch, "validation")
    fitted = validation["timestamp"].to_numpy() <= FIT_END
    center, spread = (np.asarray(params[k], dtype=np.float32) for k in ("center", "spread"))

    validation_fit = validation.filter(fitted)
    fit_hidden = np.asarray(all_hidden[fitted], dtype=np.float32)
    fit_hidden -= center
    fit_hidden /= spread
    np.clip(fit_hidden, -8, 8, out=fit_hidden)
    fit_parameters = params["arms"]["offset"]
    fit_score = validation_fit["raw"].to_numpy() + fit_hidden @ np.asarray(fit_parameters["adapted"], dtype=np.float32)
    calibration = prepare_marginal(validation_fit, fit_score, np.asarray(fit_parameters["nuisance"]), params["source_scale"])
    base_rate = float(validation_fit["target"].mean())
    prior = brentq(lambda b: probabilities(calibration, b, len(validation_fit)).mean() - base_rate, -30, 30)
    del fit_hidden, calibration

    evaluation = validation.filter(~fitted)
    eval_hidden = np.asarray(all_hidden[~fitted], dtype=np.float32)
    eval_hidden -= center
    eval_hidden /= spread
    np.clip(eval_hidden, -8, 8, out=eval_hidden)
    raw = evaluation["raw"].to_numpy()
    policies = {}
    for arm_name, label in (("offset", "offset"), ("latent_interaction", "interaction")):
        arm = params["arms"][arm_name]
        for phase in ("source", "adapted"):
            latent = raw + eval_hidden @ np.asarray(arm[phase], dtype=np.float32)
            groups = prepare_marginal(evaluation, latent, np.asarray(arm["nuisance"]), params["source_scale"])
            mean = probabilities(groups, prior, len(evaluation))
            if not np.isfinite(mean).all() or not ((0 < mean) & (mean < 1)).all():
                raise ValueError("Marginal probabilities are not finite in (0,1)")
            policies[f"{phase}_{label}_direct"] = latent
            policies[f"{phase}_{label}_marginal"] = mean
    results, changes = score_folds(evaluation, args.r02, policies)
    report = {
        "position_cap": 300, "position_semantics": "uniform zero-based slots given retained candidate count",
        "probability_link": "sigmoid of feed-centered latent score and centered slot offsets, plus shared intercept",
        "calibration": {"fit_feeds": validation_fit["feed_id"].n_unique(), "positive_rate": base_rate, "intercept": prior},
        "checkpoint_sha256": manifest["anchor_sha256"], "holdout_candidates": len(evaluation),
        "additive_arm_exact_rank_parity": True, "interaction_rank_changes": changes,
        "evaluation": results, "runtime_seconds": time.monotonic() - start,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
