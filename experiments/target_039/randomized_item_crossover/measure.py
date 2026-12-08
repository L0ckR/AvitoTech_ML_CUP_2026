"""Test auxiliary cross-context supervision from observed discordant item outcomes."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import expit
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.target_039.new_signal.positive_regimes import (
    FIT_END,
    R02,
    TUNE_END,
    design,
    load_frame,
    ordinal,
    paired_bootstrap,
    per_feed_ndcg,
    score_frame,
)

MAX_HOURS = 8
AUXILIARY_WEIGHT = 0.15
L2 = 0.02
ITERATIONS = 64


def sample(frame, data, rows):
    length = data["groups"][data["row_group"]]
    score = data["anchor"]
    candidates = (
        frame.select("feed_id", "item_id", "category_id", "user_id", "timestamp", "target")
        .with_columns(pl.Series("length", length), pl.Series("anchor", score))
        .with_row_index("row")
        .filter(pl.Series(rows))
        .filter((pl.col("user_id") > 0) & (pl.col("item_id") > 0))
    )
    keys = ["item_id", "category_id"]
    positives = candidates.filter(pl.col("target") == 1)
    negatives = candidates.filter(pl.col("target") == 0)
    complete = positives.join(negatives, on=keys, suffix="_negative").filter(
        (pl.col("feed_id") != pl.col("feed_id_negative"))
        & (pl.col("user_id") != pl.col("user_id_negative"))
    )
    pairs = (
        complete.with_columns(
            (
                (pl.col("timestamp") - pl.col("timestamp_negative")).abs() / 3600
            ).alias("hour"),
            (pl.col("length").log() - pl.col("length_negative").log())
            .abs()
            .alias("log_length"),
            (pl.col("anchor") - pl.col("anchor_negative")).abs().alias("anchor_difference"),
        )
        .filter(pl.col("hour") <= MAX_HOURS)
        .with_columns(
            (
                pl.col("hour") / 4 + pl.col("log_length") + pl.col("anchor_difference") / 2
            ).alias("distance")
        )
        .sort(["distance", "row", "row_negative"])
        .unique(subset=keys, keep="first", maintain_order=True)
        .sort(["category_id", "item_id"])
    )
    return pairs, len(complete), len(positives)


def negative_derangement(pairs):
    groups = pairs.partition_by("category_id", maintain_order=True)
    retained = pl.concat([part for part in groups if len(part) > 1])
    negative = retained["row_negative"].to_numpy()
    shuffled = []
    for part in groups:
        if len(part) < 2:
            continue
        x = np.column_stack(
            (
                part["timestamp_negative"].to_numpy() / (3600 * 4),
                np.log(part["length_negative"].to_numpy()),
                part["anchor_negative"].to_numpy() / 2,
            )
        )
        distance = cdist(x, x, metric="cityblock")
        same_user = (
            part["user_id"].to_numpy()[:, None]
            == part["user_id_negative"].to_numpy()[None, :]
        )
        distance[same_user] = 1e6
        np.fill_diagonal(distance, 1e6)
        source, target = linear_sum_assignment(distance)
        if (distance[source, target] >= 1e6).any():
            raise ValueError("No negative-user derangement inside category")
        shuffled.append(part["row_negative"].to_numpy()[target])
    placebo = np.concatenate(shuffled)
    np.testing.assert_array_equal(np.sort(negative), np.sort(placebo))
    assert (negative != placebo).all()
    return retained, placebo


def rank_features(data, fit):
    x = data["matrix"].astype(np.float64)
    center = np.nanmedian(x[fit], axis=0)
    x = np.where(np.isfinite(x), x, center)
    scale = x[fit].std(axis=0)
    x = ((x - center) / np.maximum(scale, 1e-5)).clip(-6, 6)
    names = data["matrix_features"]
    cross = [
        names.index(name)
        for name in (
            "embedding_cosine", "history_cosine_max", "history_8_max",
            "same_category_32_max", "nn_mean_rank", "nn_relative_score",
        )
    ]
    left, right = np.triu_indices(len(cross), 1)
    k = x[:, cross]
    return np.ascontiguousarray(
        np.column_stack(
            (x, np.maximum(x + 0.5, 0), np.maximum(x - 0.5, 0), k[:, left] * k[:, right])
        )
    )


def slate_distribution(logits, starts, group):
    max_per_slate = np.maximum.reduceat(logits, starts)
    stable = logits - max_per_slate[group]
    exp = np.exp(stable)
    total = np.add.reduceat(exp, starts)[group]
    return stable - np.log(total), exp / total


def train(matrix, labels, anchor, sizes, positive, negative):
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    group = np.repeat(np.arange(len(sizes)), sizes)
    target = labels / np.add.reduceat(labels, starts)[group]
    count = len(sizes)

    def loss(weight):
        log_probability, probability = slate_distribution(
            anchor + matrix @ weight, starts, group
        )
        objective = -(target @ log_probability) / count + L2 * weight.dot(weight) / 2
        gradient = (probability - target) / count
        if negative is not None:
            margin = log_probability[positive] - log_probability[negative]
            objective += AUXILIARY_WEIGHT * np.logaddexp(0, -margin).mean()
            slope = AUXILIARY_WEIGHT * (expit(margin) - 1) / len(margin)
            pair_gradient = np.zeros(len(labels))
            np.add.at(pair_gradient, positive, slope)
            np.add.at(pair_gradient, negative, -slope)
            gradient += (
                pair_gradient - np.add.reduceat(pair_gradient, starts)[group] * probability
            )
        return objective, matrix.T @ gradient + L2 * weight

    result = minimize(
        loss, np.zeros(matrix.shape[1]), jac=True, method="L-BFGS-B",
        options={"maxiter": ITERATIONS, "ftol": 1e-9, "gtol": 1e-7},
    )
    print("Trained", result.nit, result.fun, result.message, flush=True)
    return result.x, int(result.nit)


def pair_report(pairs, log_probabilities):
    positive = pairs["row"].to_numpy()
    negative = pairs["row_negative"].to_numpy()
    return {
        name: {
            "accuracy": float(np.mean(score[positive] > score[negative])),
            "logloss": float(np.mean(np.logaddexp(0, score[negative] - score[positive]))),
        }
        for name, score in log_probabilities.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination for the results JSON")
    args = parser.parse_args()
    frame, raw = load_frame()
    data = design(frame, raw)
    times, sizes, group = data["times"], data["groups"], data["row_group"]
    fit = times <= FIT_END
    early = (times > FIT_END) & (times <= TUNE_END)
    late = times > TUNE_END
    assert [int(a.sum()) for a in (fit, early, late)] == [7543, 2069, 4811]
    fit_rows = fit[group]
    pairs, count, all_pos = sample(frame, data, fit_rows)
    pairs, placebo = negative_derangement(pairs)
    positive, negative = (pairs[name].to_numpy() for name in ("row", "row_negative"))
    local_index = np.cumsum(fit_rows) - 1
    assert fit_rows[np.r_[positive, negative, placebo]].all()
    print("Fit pairs", len(pairs), "discordant before matching", count, flush=True)

    placebo_time = frame["timestamp"].to_numpy()[placebo]
    placebo_hour = np.abs(pairs["timestamp"].to_numpy() - placebo_time) / 3600
    placebo_anchor = np.abs(data["anchor"][positive] - data["anchor"][placebo])
    placebo_length = np.abs(np.log(sizes[group[positive]]) - np.log(sizes[group[placebo]]))
    result = {
        "fit": {
            "feeds": int(fit.sum()),
            "known_user_positives": all_pos,
            "discordant_pairs_before_matching": count,
            "pairs": len(pairs),
            "categories": pairs["category_id"].n_unique(),
            "auxiliary_weight": AUXILIARY_WEIGHT,
            "median_hours_actual_control": [
                float(pairs["hour"].median()), float(np.median(placebo_hour))
            ],
            "median_log_length_gap_actual_control": [
                float(pairs["log_length"].median()), float(np.median(placebo_length))
            ],
            "median_anchor_gap_actual_control": [
                float(pairs["anchor_difference"].median()), float(np.median(placebo_anchor))
            ],
        },
        "waves": {},
    }
    matrix = rank_features(data, fit_rows)
    base = data["anchor"]
    labels = data["candidate_labels"]
    features = matrix[fit_rows]
    target, anchor, groups = labels[fit_rows], base[fit_rows], sizes[fit]
    trained = {"r02": base}
    for name, pair_ids in (("listnet", None), ("crossover", negative), ("rewired", placebo)):
        switched = None if pair_ids is None else local_index[pair_ids]
        beta, iterations = train(
            features, target, anchor, groups, local_index[positive], switched
        )
        trained[name] = base + matrix @ beta
        result["fit"][f"iterations_{name}"] = iterations
    del features, matrix

    test_rows = ~fit_rows
    reference = score_frame(
        R02 / "ensemble-validation.parquet", frame.filter(test_rows)
    ).to_numpy()
    np.testing.assert_array_equal(reference, data["exact_r02"][test_rows])
    feed, item = (key[test_rows] for key in data["keys"])
    stats = {}
    log_probabilities = {}
    for name, candidate in trained.items():
        log_probabilities[name] = slate_distribution(candidate, data["starts"], group)[0]
        ranks = reference if name == "r02" else ordinal(feed, item, candidate[test_rows])
        stats[name] = per_feed_ndcg(feed, labels[test_rows], ranks)[1]

    for name, wave in (("early", early), ("late", late)):
        held_position = wave[~fit]
        exact_pairs, eligible, known = sample(frame, data, wave[group])
        users = data["users"][wave]
        result["waves"][name] = {
            "feeds": int(wave.sum()),
            "ndcg": {arm: float(scores[held_position].mean()) for arm, scores in stats.items()},
            "delta": {
                f"crossover_minus_{arm}": paired_bootstrap(
                    (stats["crossover"] - stats[arm])[held_position], users
                )
                for arm in ("rewired", "listnet", "r02")
            },
            "exact_pair_evaluation": {
                "pairs": len(exact_pairs),
                "discordant_pairs_before_matching": eligible,
                "known_user_positives": known,
                "scores": pair_report(exact_pairs, log_probabilities),
            },
        }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
