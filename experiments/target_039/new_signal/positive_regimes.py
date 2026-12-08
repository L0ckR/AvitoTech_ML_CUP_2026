"""Evaluate two positive-count regimes without using validation labels as router inputs."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.neural_fulltrain_20261117.compare import (
    ordinal,
    paired_bootstrap,
    per_feed_ndcg,
)
from experiments.target_039.learner.fit import (
    FIT_END,
    KEYS,
    OOF,
    PREPARED,
    R02,
    SEEDS,
    TUNE_END,
    score_frame,
)

CONTEXT = Path("/tmp/avito-target039/learner-context/val")
RAW_FEATURES = [
    "embedding_cosine",
    "history_cosine_max",
    "history_cosine_mean",
    "history_category_id_count",
    "history_category_id_recency",
    *(f"f{i}_feed_rank" for i in range(1, 6)),
    *(f"f{i}_feed_diff" for i in range(1, 6)),
]
CONTEXT_FEATURES = [
    "history_8_max",
    "same_category_32_max",
    "history_ema_16",
    "history_128_mean",
    "slate_same_category_mean",
    "slate_cos_support_85",
]
BASE_META = [
    *KEYS,
    "target",
    "timestamp",
    "user_id",
    "category_id",
    "feed_category_count",
]


def load_frame():
    prepared = pl.read_parquet(
        sorted((PREPARED / "val").glob("*.parquet")),
        columns=[*BASE_META, *RAW_FEATURES],
    )
    dense = pl.read_parquet(
        sorted(CONTEXT.glob("*.parquet")),
        columns=[*KEYS, *CONTEXT_FEATURES, "history_length", "history_vector_count"],
    )
    frame = prepared.join(dense, on=KEYS, how="left", validate="1:1").sort(KEYS)
    if frame["history_length"].null_count() or frame["feed_id"].n_unique() != 14423:
        raise ValueError("Wrong validation feature keys")
    fit = frame["timestamp"].to_numpy() <= FIT_END
    first, later = frame.filter(fit), frame.filter(~fit)
    raw_scores = []
    for seed in SEEDS:
        output = np.empty(len(frame), dtype=np.float32)
        output[fit] = score_frame(OOF / f"oof_nn_seed-{seed}.parquet", first)
        output[~fit] = score_frame(
            R02 / f"seed-{seed}" / "validation_predictions.parquet", later
        )
        raw_scores.append(output)
    return frame, np.stack(raw_scores, axis=1)


def design(frame, raw_scores):
    feeds, items = (frame[k].to_numpy() for k in KEYS)
    feed_ids, starts, groups = np.unique(feeds, return_index=True, return_counts=True)
    row_group = np.repeat(np.arange(len(groups)), groups)
    nn_ranks = np.stack([ordinal(feeds, items, raw) for raw in raw_scores.T], axis=1)
    averaged = nn_ranks.mean(axis=1, dtype=np.float64)
    exact = ordinal(feeds, items, averaged)
    count = groups[row_group]
    quarter = (exact.astype(np.float64) - 0.5) / count
    anchor = 0.6 * np.log(quarter / (1 - quarter))
    extras = {
        "nn_mean_rank": (averaged - 0.5) / count,
        "nn_rank_spread": np.ptp(nn_ranks, axis=1) / count,
        "category_share": frame["feed_category_count"].to_numpy() / count,
    }
    category = frame["category_id"].to_numpy()
    history = frame["history_length"].to_numpy()
    history_coverage = frame["history_vector_count"].to_numpy() / np.maximum(history, 1)
    positive = frame["target"].to_numpy().astype(np.float64)
    times = frame["timestamp"].to_numpy()[starts]
    known_users = frame["user_id"].to_numpy()[starts]

    robust = []
    level = [[] for _ in range(6)]
    for start, end in zip(starts, starts + groups):
        rows = slice(start, end)
        scores = raw_scores[rows]
        center = np.median(scores, axis=0)
        q10, q90 = np.quantile(scores, [0.1, 0.9], axis=0)
        corrected = (scores - center) / np.maximum(q90 - q10, 1e-6)
        ensemble = corrected.mean(axis=1)
        robust.append(ensemble)
        maxima = np.partition(ensemble, -min(2, len(ensemble)))[
            -min(2, len(ensemble)) :
        ]
        values = (
            len(np.unique(category[rows])),
            len(np.unique(scores.argmax(axis=0))),
            np.max(ensemble) - np.mean(ensemble),
            np.abs(np.diff(maxima)).item() if len(maxima) > 1 else 0,
            float(np.mean(q90 - q10)),
            float(extras["category_share"][rows].max()),
        )
        for series, v in zip(level, values):
            series.append(v)
    extras["nn_relative_score"] = np.concatenate(robust).clip(-10, 10)
    matrix_features = [*RAW_FEATURES, *CONTEXT_FEATURES, *extras]
    matrix = np.column_stack(
        [frame[name] for name in (*RAW_FEATURES, *CONTEXT_FEATURES)]
        + list(extras.values())
    )
    router_features = [
        "log_slate_size",
        "log_history_size",
        "history_vector_coverage",
        "categories",
        "seed_top_disagreement",
        "top_centered_score",
        "top_score_gap",
        "raw_interdecile_spread",
        "largest_category_share",
    ]
    feed_x = np.column_stack(
        [np.log1p(groups), np.log1p(history[starts]), history_coverage[starts], *level]
    )
    labels_count = np.add.reduceat(positive, starts).astype(int)
    if labels_count.min() != 1:
        raise ValueError(
            "This probe expects a labeled positive in every evaluation slate"
        )
    d = 1 / np.log2(np.arange(labels_count.max()) + 2.0)
    idcg = np.cumsum(d)[labels_count - 1]
    return {
        "keys": (feeds, items),
        "feed_ids": feed_ids,
        "groups": groups,
        "starts": starts,
        "row_group": row_group,
        "times": times,
        "users": np.where(known_users > 0, known_users, -feed_ids.astype(np.int64) - 1),
        "candidate_labels": positive,
        "labels_count": labels_count,
        "idcg": idcg,
        "exact_r02": exact,
        "anchor": anchor,
        "matrix": matrix,
        "matrix_features": matrix_features,
        "feed_matrix": feed_x,
        "feed_features": router_features,
    }


def standardize(values, seen):
    selected = values[seen]
    median = np.nanmedian(selected, axis=0)
    transformed = np.where(np.isfinite(values), values, median)
    scale = np.std(transformed[seen], axis=0).clip(1e-8)
    return np.ascontiguousarray(((transformed - median) / scale).clip(-8, 8))


def optimize_rank(x, base, y, groups, idcg, is_multi, heterogeneous):
    starts = np.r_[0, np.cumsum(groups)[:-1]]
    starts_for_rows = np.repeat(np.arange(len(groups)), groups)
    clicked_weight = y / idcg[starts_for_rows]
    feed_mass = np.add.reduceat(clicked_weight, starts)
    normalizer = feed_mass.sum()
    width = x.shape[1]
    arm = is_multi[starts_for_rows]
    penalty = np.r_[
        np.full(width, 0.002), np.full(width if heterogeneous else 0, 0.008)
    ]

    def target(weights):
        raw = base + x @ weights[:width]
        if heterogeneous:
            raw += arm * (x @ weights[width:])
        maxima = np.maximum.reduceat(raw, starts)
        shifted = raw - maxima[starts_for_rows]
        exps = np.exp(shifted)
        z = np.add.reduceat(exps, starts)
        loss = (
            np.dot(feed_mass, np.log(z)) - np.dot(clicked_weight, shifted)
        ) / normalizer
        error = (
            feed_mass[starts_for_rows] * exps / z[starts_for_rows] - clicked_weight
        ) / normalizer
        gradient = x.T @ error
        if heterogeneous:
            gradient = np.r_[gradient, x.T @ (arm * error)]
        return loss + 0.5 * np.dot(penalty, weights**2), gradient + penalty * weights

    solution = minimize(
        target,
        np.zeros(len(penalty)),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 80, "gtol": 1e-8},
    )
    if not np.isfinite(solution.fun):
        raise FloatingPointError(
            "ListNet residual did not converge to a finite objective"
        )
    return solution.x, {
        "iterations": solution.nit,
        "loss": solution.fun,
        "converged": bool(solution.success),
    }


def optimize_router(x, multi):
    design = np.column_stack([np.ones(len(x)), x])
    penalty = np.r_[0, np.full(x.shape[1], 0.02)]

    def target(weights):
        z = design @ weights
        loss = (np.logaddexp(0, z) - multi * z).mean() + 0.5 * np.dot(
            penalty, weights**2
        )
        gradient = design.T @ (expit(z) - multi) / len(multi) + penalty * weights
        return loss, gradient

    solution = minimize(target, np.zeros(x.shape[1] + 1), method="BFGS", jac=True)
    return solution.x, {"converged": bool(solution.success), "iterations": solution.nit}


def probability(score, starts, row_group):
    maxima = np.maximum.reduceat(score, starts)
    values = np.exp(score - maxima[row_group])
    return values / np.add.reduceat(values, starts)[row_group]


def auc(score, yes):
    n, m = int(yes.sum()), int((~yes).sum())
    return float((rankdata(score)[yes].sum() - n * (n + 1) / 2) / (n * m))


def run(output):
    frame, nn = load_frame()
    data = design(frame, nn)
    groups, row_group, starts = (
        data[name] for name in ("groups", "row_group", "starts")
    )
    y, k, idcg = (data[name] for name in ("candidate_labels", "labels_count", "idcg"))
    fit, tune, late = (
        data["times"] <= FIT_END,
        (data["times"] > FIT_END) & (data["times"] <= TUNE_END),
        data["times"] > TUNE_END,
    )
    if [int(mask.sum()) for mask in (fit, tune, late)] != [7543, 2069, 4811]:
        raise ValueError("Wrong temporal split")
    fit_rows = fit[row_group]
    base = data["anchor"]
    np.testing.assert_array_equal(
        data["exact_r02"][~fit_rows],
        score_frame(
            R02 / "ensemble-validation.parquet", frame.filter(~fit_rows)
        ).to_numpy(),
    )
    matrix = standardize(data["matrix"], fit_rows)
    feed_matrix = standardize(data["feed_matrix"], fit)
    multi = k > 1
    optimize_args = (
        matrix[fit_rows],
        base[fit_rows],
        y[fit_rows],
        groups[fit],
        idcg[fit],
        multi[fit],
    )
    common, common_info = optimize_rank(*optimize_args, heterogeneous=False)
    expert, expert_info = optimize_rank(*optimize_args, heterogeneous=True)
    logistic, route_info = optimize_router(feed_matrix[fit], multi[fit])
    mode_probability = expit(logistic[0] + feed_matrix @ logistic[1:])
    singleton_scores = base + matrix @ expert[: matrix.shape[1]]
    multi_scores = singleton_scores + matrix @ expert[matrix.shape[1] :]
    singleton = probability(singleton_scores, starts, row_group)
    multi_prob = probability(multi_scores, starts, row_group)
    scale = (k[multi & fit] / idcg[multi & fit]).mean()

    def mix(chance):
        w = chance[row_group]
        return (1 - w) * singleton + w * scale * multi_prob

    options = {
        "r02": base,
        "homogeneous": base + matrix @ common,
        "constant_mixture": mix(np.full(len(groups), multi[fit].mean())),
        "routed": mix(mode_probability),
        "oracle": mix(multi.astype(float)),
    }
    by_feed = {}
    for arm, score in options.items():
        feeds, items = data["keys"]
        ranks = ordinal(feeds, items, score)
        ids, result = per_feed_ndcg(feeds, y, ranks)
        np.testing.assert_array_equal(ids, data["feed_ids"])
        by_feed[arm] = result
    report = {
        "training": {
            "homogeneous": common_info,
            "heterogeneous": expert_info,
            "router": route_info,
        },
        "fit_feeds": int(fit.sum()),
        "fit_multi_positive": int((fit & multi).sum()),
        "multiclick_scale": scale,
        "features": data["matrix_features"],
        "router_features": data["feed_features"],
        "coefficients": {
            "homogeneous": common.tolist(),
            "experts": expert.tolist(),
            "router": logistic.tolist(),
        },
        "splits": {},
    }
    for name, split in (("early", tune), ("late", late)):
        users = data["users"][split]
        by_regime = {
            regime: {
                arm: float(values[sup & split].mean())
                for arm, values in by_feed.items()
            }
            for regime, sup in (("single", ~multi), ("multiple", multi))
        }
        comparisons = {
            f"{a}_vs_{b}": paired_bootstrap(
                by_feed[a][split] - by_feed[b][split], users
            )
            for a, b in (
                ("routed", "r02"),
                ("routed", "homogeneous"),
                ("routed", "constant_mixture"),
                ("oracle", "homogeneous"),
                ("homogeneous", "r02"),
            )
        }
        report["splits"][name] = {
            "router_auc": auc(mode_probability[split], multi[split]),
            "feeds": {
                "single": int((split & ~multi).sum()),
                "multiple": int((split & multi).sum()),
            },
            "ndcg": {
                arm: float(values[split].mean()) for arm, values in by_feed.items()
            },
            "ndcg_by_label_regime": by_regime,
            "comparisons": comparisons,
        }
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["splits"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
