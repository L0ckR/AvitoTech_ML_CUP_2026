"""Learn and independently measure a continuous history-to-listing transition score."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import ndtri
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [
    str(ROOT / "experiments/neural_fulltrain_20261117"),
    str(ROOT / "experiments/neural_hypotheses_20261117"),
    str(ROOT / "research/semantic_ids_20261118"),
]
from compare import KEYS, ordinal, per_feed_ndcg
from joint_analysis import paired_statistics
from quantize import load_vectors

TRAIN = Path("/tmp/avito-ml-cup-2026/neural-raw/train")
VAL = Path("/tmp/avito-model-plan/real_val")
FIT_END = 1790110848
TUNE_END = 1790233728
R02 = Path("/tmp/avito-fulltrain/results/train-r02")
OOF = Path("/tmp/avito-fulltrain/hypothesis-results/hypotheses-r02/h1")
SEEDS = (666, 42, 2026)
HISTORY = (
    "history__item_id",
    "history__item_id__embedding_idx",
    "history__category_id",
)
AGE_WEIGHT = np.exp2(-np.arange(8, dtype=np.float32) / 2)


def unit(rows):
    return rows / np.maximum(np.linalg.norm(rows, axis=-1, keepdims=True), 1e-9)


def item_vectors(indices, item_ids, vectors):
    indices, item_ids = (np.asarray(x, dtype=np.int32) for x in (indices, item_ids))
    result = np.zeros((*indices.shape, vectors.shape[1]), dtype=np.float32)
    keep = (indices >= 0) & (item_ids > 0)
    result[keep] = unit(vectors[indices[keep]].astype(np.float32))
    return result


def padded(frame, name, size):
    column = frame[name]
    lengths = column.list.len().to_numpy()
    rows = np.repeat(np.arange(len(column)), lengths)
    starts = np.r_[0, lengths.astype(np.int64).cumsum()[:-1]]
    offsets = np.arange(len(rows)) - np.repeat(starts, lengths)
    out = np.full((len(frame), size), -1, dtype=np.int32)
    out[rows, offsets] = column.explode(empty_as_null=False).to_numpy()
    return out


def training_examples(path):
    files = sorted((path / "impressions").glob("*.parquet"))
    frame = (
        pl.scan_parquet(files)
        .select(
            "feed_id",
            "timestamp",
            "user_id",
            *[pl.col(n).list.head(17) for n in HISTORY],
        )
        .filter(pl.col("user_id") > 0)
        .sort("timestamp", "feed_id")
        .unique("user_id", keep="first", maintain_order=True)
        .collect()
    )
    vectors = load_vectors(path)
    chunks = []
    for chunk in frame.iter_slices(1024):
        items, indices, cats = [padded(chunk, name, 17) for name in HISTORY]
        value = item_vectors(indices, items, vectors)
        valid = np.any(value != 0, axis=-1)
        days = chunk["timestamp"].to_numpy() // 86400
        users = chunk["user_id"].to_numpy()
        for anchor in (0, 4, 8):
            older = slice(anchor + 1, anchor + 9)
            keep = (
                valid[:, anchor]
                & (valid[:, older].sum(1) >= 2)
                & ~(items[:, older] == items[:, [anchor]]).any(1)
                & (cats[:, anchor] >= 0)
            )
            pooled = unit((value[keep, older] * AGE_WEIGHT[None, :, None]).sum(1))
            chunks.append(
                (
                    pooled,
                    value[keep, anchor],
                    cats[keep, anchor],
                    days[keep],
                    users[keep],
                )
            )
    return [np.concatenate(parts, axis=0) for parts in zip(*chunks)]


def invsqrt(covariance):
    cov = (covariance + covariance.T) * 0.5
    shrinkage = 0.1 * np.trace(cov) / len(cov)
    eigenvalues, axes = np.linalg.eigh(cov)
    return (axes / np.sqrt(eigenvalues.clip(0) + shrinkage)) @ axes.T


def train_metric(path):
    x, y, cat, day, users = training_examples(path)
    hold = ((users.astype(np.uint64) * 2654435761) % 101) < 5
    strata = day * 64 + cat
    categories = np.unique(cat[~hold])
    by_category = {
        int(c): (x[(cat == c) & ~hold].mean(0), y[(cat == c) & ~hold].mean(0))
        for c in categories
    }
    px = x[~hold].mean(0)
    py = y[~hold].mean(0)
    cross = {
        int(c): np.zeros((x.shape[1], x.shape[1]), dtype=np.float64) for c in categories
    }
    vx = np.zeros_like(next(iter(cross.values())))
    vy = np.zeros_like(vx)
    for stratum in np.unique(strata[~hold]):
        take = (strata == stratum) & ~hold
        a = x[take] - x[take].mean(0)
        b = y[take] - y[take].mean(0)
        cross[int(stratum % 64)] += a.T @ b
        vx += a.T @ a
        vy += b.T @ b
    n = int((~hold).sum())
    wx, wy = invsqrt(vx / n), invsqrt(vy / n)
    global_cross = sum(cross.values()) / n
    weight = (wx @ global_cross @ wy).astype(np.float32)
    cat_weights = {}
    for c, cov in cross.items():
        c_n = int(((cat == c) & ~hold).sum())
        shrunk = (cov + 4096 * global_cross) / (c_n + 4096)
        cat_weights[c] = (wx @ shrunk @ wy).astype(np.float32)
    metric = weight, cat_weights, px, py, by_category

    rng = np.random.default_rng(17541)
    targets, negatives = [], []
    for stratum in np.unique(strata[hold]):
        bucket = rng.permutation(np.flatnonzero((strata == stratum) & hold))
        source = bucket
        donor = np.roll(bucket, 1)
        keep = users[source] != users[donor]
        targets.extend(source[keep])
        negatives.extend(donor[keep])
    targets, negatives = np.asarray(targets), np.asarray(negatives)
    true = score_pairs(x[targets], y[targets], cat[targets], metric)
    placebo = score_pairs(x[targets], y[negatives], cat[targets], metric)
    accuracy = ((true > placebo) + 0.5 * (true == placebo)).mean(0)
    return metric, {
        "production_fit": n,
        "production_heldout_paired": len(targets),
        "production_pair_accuracy": dict(
            zip(("cosine", "global", "category"), accuracy.tolist())
        ),
    }


def score_pairs(x, y, category, metric):
    weight, cat_weights, px, py, means = metric
    globally = ((x - px) @ weight * (y - py)).sum(-1)
    conditioned = globally.copy()
    for code in np.unique(category):
        if code in cat_weights:
            take = category == code
            a, b = means[code]
            conditioned[take] = ((x[take] - a) @ cat_weights[code] * (y[take] - b)).sum(
                -1
            )
    return np.column_stack(((x * y).sum(-1), globally, conditioned))


def evaluation_features(path, metric):
    vectors = load_vectors(path)
    files = sorted((path / "impressions").glob("*.parquet"))
    frame = (
        pl.scan_parquet(files)
        .select(
            "feed_id",
            "user_id",
            "timestamp",
            "item_id",
            "item_id__embedding_idx",
            "category_id",
            *[pl.col(n).list.head(8) for n in HISTORY],
            "target",
        )
        .sort("feed_id")
        .collect()
    )
    values = []
    columns = (
        "feed_id",
        "item_id",
        "user_id",
        "timestamp",
        "target",
        "cosine",
        "global",
        "category",
    )
    for (
        feed,
        user,
        timestamp,
        ids,
        ix,
        cat,
        history_ids,
        hx,
        _,
        target,
    ) in frame.iter_rows():
        history = item_vectors(hx, history_ids, vectors)
        y = item_vectors(ix, ids, vectors)
        n = len(ids)
        context = unit((history * AGE_WEIGHT[: len(history), None]).sum(0))
        x = np.broadcast_to(context, y.shape)
        score = score_pairs(x, y, np.asarray(cat), metric)
        score[(~y.any(1)) | (~np.any(context))] = 0
        values.append(
            pl.DataFrame(
                [
                    np.full(n, feed, dtype=np.int32),
                    np.asarray(ids, dtype=np.int32),
                    np.full(n, user, dtype=np.int32),
                    np.full(n, timestamp, dtype=np.int32),
                    np.asarray(target, dtype=np.int8),
                    *score.T,
                ],
                schema=columns,
            )
        )
    return pl.concat(values).sort(KEYS)


def load_scores(frame, is_fit):
    scores = []
    for seed in SEEDS:
        path = (
            OOF / f"oof_nn_seed-{seed}.parquet"
            if is_fit
            else R02 / f"seed-{seed}/validation_predictions.parquet"
        )
        scored = pl.read_parquet(path, columns=[*KEYS, "target", "score"]).sort(KEYS)
        if not scored.select(*KEYS, "target").equals(frame.select(*KEYS, "target")):
            raise ValueError(f"Bad replay keyed alignment in {path}")
        scores.append(scored["score"].to_numpy())
    return np.column_stack(scores).astype(np.float64)


def design(frame, is_fit, feature_names=("cosine", "global", "category")):
    feed, item = (frame[c].to_numpy() for c in KEYS)
    _, starts, counts = np.unique(feed, return_index=True, return_counts=True)
    original = load_scores(frame, is_fit)
    original_ranks = np.column_stack([ordinal(feed, item, s) for s in original.T])
    ordinal_mean = original_ranks.mean(1)
    retrieval = frame.select(feature_names).to_numpy().astype(np.float64)
    geometry = np.empty((len(feed), 5 + len(feature_names)), dtype=np.float64)
    for start, count in zip(starts, counts):
        slot = slice(start, start + count)
        raw = original[slot]
        center = raw.mean(0)
        deviation = raw.std(0)
        standardized = np.clip((raw - center) / np.maximum(deviation, 1e-6), -5, 5)
        extra = retrieval[slot]
        extra = np.column_stack([rankdata(s) for s in extra.T])
        normalized = ndtri((extra - 0.5) / count)
        geometry[slot] = np.column_stack(
            [
                ndtri((ordinal_mean[slot] - 0.5) / count),
                standardized.mean(1),
                np.mean(standardized**2, axis=1),
                ordinal_mean[slot] / count,
                (ordinal_mean[slot] / count) ** 8,
                normalized,
            ]
        )
    return geometry, ordinal_mean, starts, counts


def fit_logit(x, starts, counts, target):
    groups = np.repeat(np.arange(len(starts)), counts)
    positive_count = np.add.reduceat(target, starts)
    feed_weight = (positive_count > 0) / (positive_count > 0).sum()
    positive = target / np.maximum(positive_count[groups], 1)
    regularization = 0.001

    def derivatives(weight):
        linear = x @ weight
        safe = linear - np.maximum.reduceat(linear, starts)[groups]
        exp = np.exp(safe)
        denom = np.add.reduceat(exp, starts)
        prob = exp / denom[groups]
        loss = np.dot(
            feed_weight, np.log(denom) - np.add.reduceat(positive * safe, starts)
        )
        grad = x.T @ ((prob - positive) * feed_weight[groups])
        return loss + 0.5 * regularization * np.sum(
            weight**2
        ), grad + regularization * weight

    result = minimize(derivatives, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True)
    if not result.success:
        raise ValueError(f"Conditional logistic fit failed: {result.message}")
    return result.x


def validate(frame):
    fit = frame.filter(pl.col("timestamp") <= FIT_END)
    val = frame.filter(pl.col("timestamp") > FIT_END)
    x, _, train_starts, train_counts = design(fit, True)
    fitted = {
        name: fit_logit(x[:, :n], train_starts, train_counts, fit["target"].to_numpy())
        for name, n in (("calibration_control", 6), ("transition_calibration", 8))
    }
    val_x, rank_mean, starts, counts = design(val, False)
    feed, item, target, user, timestamp = [
        val[name].to_numpy() for name in (*KEYS, "target", "user_id", "timestamp")
    ]
    base_ranks = ordinal(feed, item, rank_mean)
    ref = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(KEYS)
    if not ref.select(*KEYS, "target").equals(val.select(*KEYS, "target")):
        raise ValueError("Invalid r02 comparison keys or labels")
    np.testing.assert_array_equal(base_ranks, ref["score"])
    value = {
        "r02": base_ranks,
        **{
            name: ordinal(feed, item, val_x[:, : len(w)] @ w)
            for name, w in fitted.items()
        },
    }
    for name in ("cosine", "global", "category"):
        signal = val[name].to_numpy()
        ranked = np.concatenate(
            [rankdata(signal[s : s + n]) for s, n in zip(starts, counts)]
        )
        value[f"blend05_{name}"] = ordinal(feed, item, 0.95 * rank_mean + 0.05 * ranked)
    per_feed = {
        name: per_feed_ndcg(feed, target, prediction)[1]
        for name, prediction in value.items()
    }
    early = timestamp[starts] <= TUNE_END
    users = np.where(user[starts] > 0, user[starts], -feed[starts].astype(np.int64) - 1)
    result = {}
    for s, select in (("early", early), ("late", ~early)):
        metrics = {name: float(v[select].mean()) for name, v in per_feed.items()}
        comparisons = {
            name: paired_statistics((v - per_feed["r02"])[select], users[select])
            for name, v in per_feed.items()
            if name != "r02"
        }
        comparisons["transition_vs_control"] = paired_statistics(
            (per_feed["transition_calibration"] - per_feed["calibration_control"])[
                select
            ],
            users[select],
        )
        result[s] = {"ndcg": metrics, "comparisons": comparisons}
    out = pl.DataFrame(
        {"feed_id": feed[starts], "early": early, "user_cluster": users, **per_feed}
    )
    return result, fitted, out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metric, training = train_metric(TRAIN)
    print(json.dumps(training), flush=True)
    frame = evaluation_features(VAL, metric)
    result, coefficients, per_feed = validate(frame)
    report = {
        "training": training,
        "evaluation": result,
        "fitted_coefficients": {k: v.tolist() for k, v in coefficients.items()},
    }
    (args.output / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    per_feed.write_parquet(args.output / "per_feed.parquet")
    print(json.dumps({s: v["ndcg"] for s, v in result.items()}), flush=True)


if __name__ == "__main__":
    main()
