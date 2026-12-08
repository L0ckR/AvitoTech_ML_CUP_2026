"""Test a supervised user-to-listing bilinear residual with a diagonal control."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import ndtri

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from experiments.target_039.retrieval.measure import (
    FIT_END, KEYS, R02, TUNE_END, VAL, item_vectors, load_scores, load_vectors,
    ordinal, paired_statistics, per_feed_ndcg, unit,
)

RIDGE = 0.002
ZCA_SHRINKAGE = 0.3
ARMS = ("item", "diagonal", "full")


def raw():
    slates = pl.scan_parquet(VAL / "impressions/*.parquet").select(
        "feed_id", "user_id", "timestamp", "user_embedding", "item_id",
        "item_id__embedding_idx", "category_id", "target",
    ).sort("feed_id").collect()
    columns = ("item_id", "item_id__embedding_idx", "category_id", "target")
    rows = slates.select("feed_id", "timestamp", *columns).explode(*columns).sort(KEYS)
    if rows.select(pl.struct(KEYS).n_unique()).item() != len(rows):
        raise ValueError("Randomized data must have unique candidate keys")
    vecs = item_vectors(rows["item_id__embedding_idx"], rows["item_id"], load_vectors(VAL))
    users = unit(slates["user_embedding"].list.to_array(vecs.shape[1]).to_numpy().astype(np.float32))
    return slates, rows, users, vecs


def whitening(values):
    present = values.any(1)
    v = values[present]
    mean = v.mean(0)
    v -= mean
    covariance = v.T @ v / len(v)
    eigenvalues, basis = np.linalg.eigh(covariance.astype(np.float64))
    scale = np.sqrt((eigenvalues.clip(min=0) + ZCA_SHRINKAGE * eigenvalues.mean()) * values.shape[1])
    return mean, ((basis / scale) @ basis.T).astype(np.float32)


def transform(values, mean, matrix):
    result = (values - mean) @ matrix
    result[~values.any(1)] = 0
    return result


class PackedSlates:
    def __init__(self, slates, rows, users, items, *, fit):
        self.feed, self.item = (rows[key].to_numpy() for key in KEYS)
        feeds, self.starts, self.counts = np.unique(self.feed, return_index=True, return_counts=True)
        if not np.array_equal(feeds, slates["feed_id"].to_numpy()):
            raise ValueError("Rows and feed vectors are misaligned")
        self.group = np.repeat(np.arange(len(feeds)), self.counts)
        self.target = rows["target"].to_numpy()
        self.category = rows["category_id"].to_numpy()
        self.users = users
        self.items = items
        score = load_scores(rows, fit)
        self.seed_average = np.mean([ordinal(self.feed, self.item, s) for s in score.T], axis=0, dtype=np.float64)
        self.r02 = ordinal(self.feed, self.item, self.seed_average)
        self.anchor = ndtri((self.r02 - 0.5) / self.counts[self.group]).astype(np.float32)

    def score(self, parameters, mode):
        width = self.users.shape[1]
        result = parameters[0] * self.anchor + self.items @ parameters[1:1 + width]
        if mode != "item":
            matrix = parameters[1 + width:]
            profile = self.users * matrix if mode == "diagonal" else self.users @ matrix.reshape(width, width)
            result += np.einsum("ij,ij->i", self.items, profile[self.group])
        return result


def train(data, mode):
    width = data.users.shape[1]
    extra = {"item": 0, "diagonal": width, "full": width * width}[mode]
    n_target = np.add.reduceat(data.target, data.starts)
    positive = data.target / n_target.clip(min=1)[data.group]
    feed_weight = (n_target > 0) / max(1, (n_target > 0).sum())
    row_weight = feed_weight[data.group]
    initial = np.zeros(1 + width + extra, dtype=np.float64)
    initial[0] = 1.0

    def objective(weight):
        logit = data.score(weight.astype(np.float32), mode).astype(np.float64)
        stable = logit - np.maximum.reduceat(logit, data.starts)[data.group]
        exp = np.exp(stable)
        partition = np.add.reduceat(exp, data.starts)
        likelihood = np.dot(feed_weight, np.log(partition)) - (row_weight * positive) @ stable
        penalized = weight.copy()
        penalized[0] = 0
        delta = ((exp / partition[data.group] - positive) * row_weight).astype(np.float32)
        gradient = np.empty_like(weight)
        gradient[0] = np.dot(delta, data.anchor)
        gradient[1:1 + width] = delta @ data.items
        if mode != "item":
            pooled = np.add.reduceat(data.items * delta[:, None], data.starts, axis=0)
            cross = (data.users * pooled).sum(0) if mode == "diagonal" else data.users.T @ pooled
            gradient[1 + width:] = cross.ravel()
        return likelihood + 0.5 * RIDGE * (penalized @ penalized), gradient + RIDGE * penalized

    bounds = [(0.01, None)] + [(None, None)] * (len(initial) - 1)
    fit = minimize(objective, initial, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 65, "ftol": 1e-9})
    if not np.isfinite(fit.fun) or fit.status not in (0, 1):
        raise ValueError(f"Invalid {mode} fit: {fit.message}")
    return fit.x.astype(np.float32), {"iterations": fit.nit, "converged": bool(fit.success), "objective": fit.fun, "anchor_coefficient": float(fit.x[0])}


def evaluate(reference, held, weights):
    archive = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(KEYS)
    for column, expected in (("feed_id", held.feed), ("item_id", held.item), ("target", held.target)):
        np.testing.assert_array_equal(archive[column], expected)
    np.testing.assert_array_equal(archive["score"], held.r02)
    ids, baseline = per_feed_ndcg(held.feed, held.target, held.r02)
    np.testing.assert_array_equal(ids, reference["feed_id"])
    values = {"r02": baseline}
    original_slots = np.lexsort((-held.r02, held.category, held.feed))
    for mode, weight in weights.items():
        direct = ordinal(held.feed, held.item, held.score(weight, mode))
        blended = ordinal(held.feed, held.item, 0.75 * held.seed_average + 0.25 * direct)
        reorder = np.lexsort((-blended, held.category, held.feed))
        slotted = held.r02.copy()
        slotted[reorder] = held.r02[original_slots]
        for suffix, score in (("direct", direct), ("blend25", blended), ("slots", slotted)):
            values[f"{mode}_{suffix}"] = per_feed_ndcg(held.feed, held.target, score)[1]

    timestamp, user = (reference[name].to_numpy() for name in ("timestamp", "user_id"))
    clusters = np.where(user > 0, user, -ids.astype(np.int64) - 1)
    time = timestamp <= TUNE_END
    contrasts = [(name, "r02") for name in values if name != "r02"]
    contrasts += [(f"full_{mode}", f"diagonal_{mode}") for mode in ("direct", "blend25", "slots")]
    result = {}
    for split, mask in (("tuning", time), ("late", ~time)):
        result[split] = {
            "ndcg": {name: float(value[mask].mean()) for name, value in values.items()},
            "comparisons": {f"{a}_vs_{b}": paired_statistics((values[a] - values[b])[mask], clusters[mask]) for a, b in contrasts},
        }
    return result


def main(output):
    slates, rows, users, items = raw()
    fit_users = slates["timestamp"].to_numpy() <= FIT_END
    fit_items = rows["timestamp"].to_numpy() <= FIT_END
    users = transform(users, *whitening(users[fit_users]))
    items = transform(items, *whitening(items[fit_items]))
    fit = PackedSlates(slates.filter(fit_users), rows.filter(fit_items), users[fit_users], items[fit_items], fit=True)
    info, weights = {}, {}
    for mode in ARMS:
        weights[mode], info[mode] = train(fit, mode)
        print(json.dumps({"arm": mode, **info[mode]}), flush=True)
    del fit
    late_slates = slates.filter(~fit_users)
    held = PackedSlates(late_slates, rows.filter(~fit_items), users[~fit_users], items[~fit_items], fit=False)
    result = {"training": info, "fit_feeds": int(fit_users.sum()), "fit_candidates": int(fit_items.sum()), "results": evaluate(late_slates, held, weights)}
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
