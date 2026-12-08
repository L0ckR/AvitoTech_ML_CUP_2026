"""Estimate chronological randomized-feedback residuals for related candidates."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "research/semantic_ids_20261118")]
from experiments.neural_fulltrain_20261117.compare import (
    ordinal,
    paired_bootstrap,
    per_feed_ndcg,
)
from experiments.target_039.learner.context import normalize, retrieve, vectors
from experiments.target_039.learner.fit import FIT_END, R02, TUNE_END, score_frame
from quantize import encode

RAW = Path("/tmp/avito-model-plan/real_val")
CACHE = Path("/tmp/avito-goal-039-architecture/production-scores-894455fd3bf6.parquet")
ITEM_FIELDS = ("item_id", "category_id", "target", "item_id__embedding_idx")
CODEBOOKS = ROOT / "research/semantic_ids_20261118/codebooks.npz"
SMOOTHING = 0.15
MAX_NEIGHBORS = 32
ITEM_SIMILARITY_MIN = 0.8


def read():
    raw = pl.scan_parquet(sorted((RAW / "impressions").glob("*.parquet")))
    metadata = (
        raw.select("feed_id", "timestamp", "user_id", "user_embedding")
        .sort("feed_id")
        .collect()
    )
    candidates = (
        raw.select("feed_id", *ITEM_FIELDS)
        .explode(ITEM_FIELDS)
        .sort("feed_id", "item_id")
        .collect()
    )
    feed, starts, sizes = np.unique(
        candidates["feed_id"].to_numpy(), return_index=True, return_counts=True
    )
    np.testing.assert_array_equal(feed, metadata["feed_id"].to_numpy())
    item = candidates["item_id"].to_numpy()
    category = candidates["category_id"].to_numpy()
    row_feed = np.repeat(np.arange(len(feed)), sizes)
    timestamp = metadata["timestamp"].to_numpy()
    fit = timestamp <= FIT_END
    production = ordinal(feed[row_feed], item, score_frame(CACHE, candidates))
    ranks = production.copy()
    ranks[~fit[row_feed]] = score_frame(
        R02 / "ensemble-validation.parquet", candidates.filter((~fit)[row_feed])
    )
    raw_indices = candidates["item_id__embedding_idx"].to_numpy()
    image_vectors = vectors(RAW)
    unique_indices, inverse = np.unique(raw_indices, return_inverse=True)
    with np.load(CODEBOOKS) as codes:
        storage = np.zeros((len(unique_indices), 128), dtype=np.int8)
        storage[unique_indices >= 0] = image_vectors[
            unique_indices[unique_indices >= 0]
        ]
        code_parts = encode(storage, (codes["first"], codes["second"]))
    sid = code_parts[inverse]
    code = (category.astype(np.int32) * 4096 + 64 * sid[:, 0] + sid[:, 1]).astype(
        np.int32
    )
    code[(category <= 0) | (sid[:, 0] < 0)] = -1
    image, _ = retrieve(image_vectors, raw_indices)
    users, _ = normalize(
        np.asarray(metadata["user_embedding"].to_list(), dtype=np.float32)
    )
    ids = metadata["user_id"].to_numpy()
    target = candidates["target"].to_numpy().astype(np.float64)
    clicks = np.add.reduceat(target, starts).astype(int)
    idcg = np.cumsum(1.0 / np.log2(np.arange(clicks.max()) + 2.0))[clicks - 1]
    return {
        "feed": feed,
        "item": item,
        "category": category,
        "sid": code,
        "timestamp": timestamp,
        "users": users,
        "user_id": ids,
        "row_feed": row_feed,
        "ranks": ranks,
        "production": production,
        "target": target,
        "clicks": clicks,
        "idcg": idcg,
        "sizes": sizes,
        "images": image,
        "starts": starts,
        "fit": fit,
    }


def anchor_scores(rank, row_sizes):
    percentile = (rank.astype(np.float64) - 0.5) / row_sizes
    return np.log(percentile / (1 - percentile))


def fit_offset(base, design, labels, sizes, intercept, penalty=0.001):
    """Fit a few monotone corrections to a fixed within-feed anchor."""
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    group = np.repeat(np.arange(len(sizes)), sizes)
    label_mass = np.add.reduceat(labels, starts)
    total = label_mass.sum()

    def objective(weights):
        raw = base * intercept + design @ weights
        centered = raw - np.maximum.reduceat(raw, starts)[group]
        exps = np.exp(centered)
        z = np.add.reduceat(exps, starts)
        loss = (np.dot(label_mass, np.log(z)) - np.dot(labels, centered)) / total
        error = label_mass[group] * exps / z[group] - labels
        gradient = design.T @ error / total
        return loss + 0.5 * penalty * np.dot(
            weights, weights
        ), gradient + penalty * weights

    fit = minimize(
        objective,
        np.full(design.shape[1], 0.05),
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.0, 4.0)] * design.shape[1],
        options={"maxiter": 60},
    )
    if not fit.success:
        raise RuntimeError(f"Calibration failed: {fit.message}")
    return fit.x


def grouped(keys, known):
    rows = np.flatnonzero(known)
    order = rows[np.argsort(keys[rows], kind="stable")]
    values, starts = np.unique(keys[order], return_index=True)
    return dict(zip(values.tolist(), np.split(order, starts[1:])))


def residual_control(data, donor, expected, observed):
    indices = np.flatnonzero(donor)
    row_feed = data["row_feed"][indices]
    rank = data["production"][indices]
    size = data["sizes"][row_feed]
    decile = np.minimum(((rank - 1) * 10 / size).astype(np.int32), 9)
    hour = (data["timestamp"][row_feed] - data["timestamp"].min()) // 3600
    strata = hour * 1024 + data["category"][indices].astype(np.int32) * 10 + decile
    groups = grouped(strata, np.ones(len(indices), dtype=bool))
    rng = np.random.default_rng(20261118)
    differences = (observed - expected)[indices]
    shuffled = np.empty(len(indices), dtype=np.float64)
    for rows in groups.values():
        shuffled[rows] = rng.permutation(differences[rows])
    result = observed - expected
    result[indices] = shuffled
    return result


def retrieve_features(data, source_feeds, query_feeds, expected, observed):
    row_feed = data["row_feed"]
    donors, queries = source_feeds[row_feed], query_feeds[row_feed]
    if (
        donors.any()
        and data["timestamp"][source_feeds].max()
        >= data["timestamp"][query_feeds].min()
    ):
        raise ValueError("A donor timestamp is at or after its query")
    residual = observed - expected
    placebo = residual_control(data, donors, expected, observed)
    out = np.zeros((len(row_feed), 3), dtype=np.float64)
    shadow = np.zeros_like(out)
    support = np.zeros_like(out, dtype=np.int32)
    user_ids = data["user_id"][row_feed]

    def accumulate(rows, columns, weights, index):
        out[rows, index] = (weights @ residual[columns]) / (
            weights @ expected[columns] + SMOOTHING
        )
        shadow[rows, index] = (weights @ placebo[columns]) / (
            weights @ expected[columns] + SMOOTHING
        )
        support[rows, index] = np.count_nonzero(weights > 0, axis=1)

    for mode, keys in (("id", data["item"]), ("semantic", data["sid"])):
        valid = keys > 0
        source = grouped(keys, donors & valid)
        request = grouped(keys, queries & valid)
        for key in request.keys() & source.keys():
            columns = source[key]
            rows_all = request[key]
            for start in range(0, len(rows_all), 128):
                rows = rows_all[start : start + 128]
                row_users, donor_users = (
                    user_ids[rows, None],
                    user_ids[columns][None, :],
                )
                allow = ~((row_users > 0) & (row_users == donor_users))
                cosine_user = (
                    data["users"][row_feed[rows]] @ data["users"][row_feed[columns]].T
                )
                user_weight = np.exp(2.0 * (cosine_user.clip(-1.0, 1.0) - 1))
                if mode == "id":
                    accumulate(rows, columns, user_weight * allow, 0)
                    continue
                allow &= data["item"][rows, None] != data["item"][columns][None, :]
                cosine_item = data["images"][rows] @ data["images"][columns].T
                strength = ((cosine_item - ITEM_SIMILARITY_MIN).clip(0, 0.2) / 0.2) ** 2
                weights = strength * allow
                if len(columns) > MAX_NEIGHBORS:
                    nearest = np.argpartition(-weights, MAX_NEIGHBORS - 1, axis=1)[
                        :, :MAX_NEIGHBORS
                    ]
                    top_only = np.zeros_like(allow)
                    np.put_along_axis(top_only, nearest, True, axis=1)
                    weights *= top_only
                accumulate(rows, columns, weights, 1)
                accumulate(rows, columns, weights * user_weight, 2)
        print(
            json.dumps(
                {
                    "stage": mode,
                    "covered": np.count_nonzero(support > 0, axis=0).tolist(),
                }
            ),
            flush=True,
        )
    return out.clip(-4, 4), shadow.clip(-4, 4), support


def main(output):
    data = read()
    times, groups, starts, row_feed = (
        data[name] for name in ("timestamp", "sizes", "starts", "row_feed")
    )
    fit = data["fit"]
    ordered = np.sort(times[fit])
    cutoff = ordered[int(0.6 * len(ordered))]
    donor = fit & (times <= cutoff)
    calibration = fit & ~donor
    held = ~fit
    evaluation = {
        "early": (times > FIT_END) & (times <= TUNE_END),
        "late": times > TUNE_END,
    }
    rank = data["ranks"]
    base = anchor_scores(rank, groups[row_feed])
    reference = anchor_scores(data["production"], groups[row_feed])
    clicks, idcg, target = (data[name] for name in ("clicks", "idcg", "target"))
    label_gain = target / idcg[row_feed]
    seen = donor[row_feed]
    scale = fit_offset(
        reference[seen], reference[seen, None], label_gain[seen], groups[donor], 0
    )[0]
    if scale <= 0:
        raise ValueError("Base calibration reversed the archived rank")
    shifted = scale * reference
    shifted -= np.maximum.reduceat(shifted, starts)[row_feed]
    exp = np.exp(shifted)
    expected = (clicks / idcg)[row_feed] * exp / np.add.reduceat(exp, starts)[row_feed]
    print(
        json.dumps(
            {
                "stage": "split",
                "donors": int(donor.sum()),
                "calibration": int(calibration.sum()),
                "held": int(held.sum()),
                "max_donor_timestamp": int(times[donor].max()),
                "lowest_calibration_timestamp": int(times[calibration].min()),
                "scale": scale,
            }
        ),
        flush=True,
    )
    X_fit, _, _ = retrieve_features(data, donor, calibration, expected, label_gain)
    X, placebo, support = retrieve_features(data, fit, held, expected, label_gain)
    arms = {
        "exact": [0],
        "semantic_item_only": [1],
        "semantic_joint": [2],
        "exact_plus_joint": [0, 2],
    }
    row_mask = calibration[row_feed]
    coefficients = {}
    all_scores = {"r02": scale * base}
    for name, columns in arms.items():
        coeff = fit_offset(
            base[row_mask],
            X_fit[row_mask][:, columns],
            label_gain[row_mask],
            groups[calibration],
            scale,
        )
        coefficients[name] = coeff.tolist()
        all_scores[name] = scale * base + X[:, columns] @ coeff
        all_scores[f"{name}_permuted"] = scale * base + placebo[:, columns] @ coeff
    by_feed = {}
    feeds = data["feed"][row_feed]
    for name, score in all_scores.items():
        ranked = ordinal(feeds, data["item"], score)
        if name == "r02":
            np.testing.assert_array_equal(rank, ranked)
        ids, values = per_feed_ndcg(feeds, target, ranked)
        np.testing.assert_array_equal(data["feed"], ids)
        by_feed[name] = values
    reports = {}
    for split, mask in evaluation.items():
        selected = mask[row_feed]
        groups_with_evidence = np.add.reduceat(support > 0, starts, axis=0) > 0
        users = np.where(
            data["user_id"] > 0, data["user_id"], -data["feed"].astype(np.int64) - 1
        )
        comparison = {
            f"{arm}_vs_{base}": paired_bootstrap(
                by_feed[arm][mask] - by_feed[base][mask], users[mask]
            )
            for arm, controls in {
                **{s: ("r02", f"{s}_permuted") for s in arms},
                "semantic_joint": (
                    "r02",
                    "semantic_joint_permuted",
                    "semantic_item_only",
                ),
            }.items()
            for base in controls
        }
        reports[split] = {
            "feeds": int(mask.sum()),
            "rows": int(selected.sum()),
            "ndcg": {
                arm: float(values[mask].mean()) for arm, values in by_feed.items()
            },
            "covered_rows_by_feature": np.count_nonzero(
                support[selected] > 0, axis=0
            ).tolist(),
            "covered_feeds_by_feature": np.count_nonzero(
                groups_with_evidence[mask], axis=0
            ).tolist(),
            "mean_neighbors_by_feature": support[selected].mean(axis=0).tolist(),
            "comparisons": comparison,
        }
    output.write_text(
        json.dumps(
            {
                "donor_split_cutoff": int(cutoff),
                "calibration_feeds": int(calibration.sum()),
                "earliest_donor_feeds": int(donor.sum()),
                "total_donor_feeds_at_eval": int(fit.sum()),
                "base_scale": scale,
                "coefficients": coefficients,
                "splits": reports,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(json.dumps({"coefficients": coefficients, "splits": reports}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    main(parser.parse_args().output)
