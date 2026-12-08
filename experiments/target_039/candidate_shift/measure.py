"""Measure item-wise domain weighting in a paired frozen ListNet continuation."""

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(HERE.parent / "observation_model")]
from neural_probe import FeedLoss, SOURCE_HEAD_RIDGE, fit, load_part
from experiments.target_039.replay_pair import (
    MAIN, KEYS, checked_validation, independent_ensemble, metrics_for, raw_validation, record,
)
from experiments.neural_fulltrain_20261117.compare import ordinal

CACHE = Path("/tmp/avito-observation-neural-039")
PREP = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features")
SOURCE = Path("/tmp/avito-ml-cup-2026/neural-raw/train/impressions")
VAL = Path("/tmp/avito-model-plan/real_val")
FIT_END = 1790110848
SEED = 771
ABSOLUTE = [f"f{i}" for i in range(1, 6)]
FEATURES = ["category_id", *ABSOLUTE, "embedding_cosine", "embedding_missing", "history_cosine_max",
            "history_category_id_count", "feed_size", "feed_category_count",
            *(f"{col}_feed_{kind}" for col in ABSOLUTE for kind in ("rank", "diff"))]


def sampled_source(skip):
    paths = [p for p in sorted(SOURCE.glob("*.parquet")) if p.name not in skip and (PREP / "train" / p.name).is_file()]
    chosen = [paths[i] for i in np.linspace(0, len(paths) - 1, 8, dtype=int)]
    if len(set(chosen)) != 8:
        raise ValueError("Expected eight disjoint production shards for the domain classifier")
    parts = []
    for path in chosen:
        source = pl.scan_parquet(PREP / "train" / path.name).select("feed_id", *FEATURES)
        sample = source.select("feed_id").unique().sort("feed_id").collect().sample(n=640, seed=SEED)
        parts.append(source.join(sample.lazy(), on="feed_id", how="semi").collect())
    return pl.concat(parts), [p.name for p in chosen]


def sample_weights(frame):
    length = frame["feed_size"].to_numpy()
    count = frame.select(pl.len().over("feed_id")).to_series().to_numpy()
    if not np.array_equal(count, length) or not (length > 0).all():
        raise ValueError("Bad weight denominator")
    weight = 1.0 / length
    return weight / weight.sum()


def scores(frame, model):
    return model.predict(frame.select(FEATURES).to_numpy(), raw_score=True, num_threads=4).astype(np.float32)


def weighted_auc(source, target, source_weight, target_weight):
    joined = np.r_[source, target]
    order = np.argsort(joined, kind="stable")
    begins = np.r_[0, np.flatnonzero(np.diff(joined[order])) + 1]
    negatives = np.add.reduceat(np.r_[source_weight, np.zeros(len(target))][order], begins)
    positives = np.add.reduceat(np.r_[np.zeros(len(source)), target_weight][order], begins)
    earlier = np.cumsum(negatives) - 0.5 * negatives
    return float(positives @ earlier / (negatives.sum() * positives.sum()))


def ratio(frame, model):
    z = scores(frame, model)
    grouping = FeedLoss(frame)
    shift = grouping.center(z)
    return np.clip(shift, -np.log(4), np.log(4)).astype(np.float32)


def importance_loss(frame, log_weight, *, target_weight):
    grouping = FeedLoss(frame)
    target = grouping.target
    if target_weight:
        target = target * np.exp(log_weight)
        target /= np.add.reduceat(target, grouping.starts)[grouping.groups]

    def loss_gradient(logits):
        # Constant per-candidate terms from the importance weights cancel in contrasts of model weights.
        weighted = logits + log_weight
        centered = weighted - np.maximum.reduceat(weighted, grouping.starts)[grouping.groups]
        exp = np.exp(centered)
        partition = np.add.reduceat(exp, grouping.starts)
        loss = (np.log(partition) - np.add.reduceat(target * centered, grouping.starts)).mean(dtype=np.float64)
        return loss, (exp / partition[grouping.groups] - target) * grouping.weight

    return loss_gradient


def source_readout(hidden, offset, objective):
    def evaluate(w):
        penalty = SOURCE_HEAD_RIDGE * w
        loss, gradient = objective(offset + hidden @ w.astype(np.float32))
        return loss + 0.5 * w @ penalty, hidden.T @ gradient + penalty

    optimum = minimize(evaluate, np.zeros(hidden.shape[1]), method="L-BFGS-B", jac=True,
                       options={"gtol": 2e-6, "ftol": 1e-10, "maxiter": 300})
    if not optimum.success and np.max(np.abs(optimum.jac)) > 1e-4:
        raise ValueError(str(optimum.message))
    return optimum.x.astype(np.float32), {"iterations": optimum.nit, "gradient_max": float(abs(optimum.jac).max())}


def source_data(manifest):
    tables, hidden = [], []
    for name, item in manifest.items():
        if not name.startswith("production-"):
            continue
        frame, values = load_part(CACHE, name)
        features = pl.read_parquet(PREP / "train" / item["part"], columns=[*KEYS, "pos", *[c for c in FEATURES if c not in frame.columns]])
        joined = frame.join(features, on=[*KEYS, "pos"], how="left", validate="1:1", maintain_order="left")
        if joined["category_id"].null_count() or len(joined) != len(values):
            raise ValueError(f"Feature join failed: {name}")
        tables.append(joined)
        hidden.append(np.asarray(values))
    return pl.concat(tables), np.concatenate(hidden)


def fit_domain(source, randomized):
    prepared = pl.scan_parquet(PREP / "val/*.parquet").filter(pl.col("timestamp") <= FIT_END).select("feed_id", *FEATURES).collect()
    take = prepared["feed_id"].to_numpy() % 5 == 4
    fit, hold = prepared.filter(~take), prepared.filter(take)
    training = pl.concat([randomized, fit])
    data = lgb.Dataset(training.select(FEATURES).to_numpy(), label=np.r_[np.zeros(len(randomized)), np.ones(len(fit))],
                       weight=np.r_[sample_weights(randomized), sample_weights(fit)] * (len(training) / 2),
                       feature_name=FEATURES, categorical_feature=["category_id"])
    model = lgb.train({"objective": "binary", "learning_rate": 0.07, "num_leaves": 31, "max_depth": 5,
                       "min_data_in_leaf": 64, "lambda_l2": 1.0, "verbosity": -1, "num_threads": 4, "seed": SEED,
                       "deterministic": True, "force_col_wise": True}, data, 160)
    z, t = scores(source, model), scores(hold, model)
    estimate = weighted_auc(z, t, sample_weights(source), sample_weights(hold))
    normalized = ratio(source, model)
    weights = np.exp(normalized)
    groups = FeedLoss(source)
    weights *= groups.counts[groups.groups] / np.add.reduceat(weights, groups.starts)[groups.groups]
    left, right = source.select(ABSOLUTE).to_numpy(), hold.select(ABSOLUTE).to_numpy()
    target = np.average(right, axis=0, weights=sample_weights(hold))
    before = np.average(left, axis=0, weights=sample_weights(source))
    after = np.average(left, axis=0, weights=sample_weights(source) * weights)
    return model, {"auc": estimate, "domain_fit_rows": [len(randomized), len(fit)], "domain_hold_rows": [len(source), len(hold)],
                   "centered_log_weight_std": float(normalized.std()), "mean_absolute_f_shift": [float(abs(before - target).mean()), float(abs(after - target).mean())]}


def run(output):
    manifest = json.loads((CACHE / "manifest.json").read_text())
    classify, shards = sampled_source({v["part"] for k, v in manifest.items() if k.startswith("production-")})
    frames, hidden = source_data(manifest)
    hold = frames["holdout"].to_numpy()
    rank_fit, audit = frames.filter(~hold), frames.filter(hold)
    model, matching = fit_domain(audit, classify)
    z = ratio(rank_fit, model)
    starts = FeedLoss(rank_fit).starts
    rng = np.random.default_rng(SEED)
    shuffle = np.concatenate([rng.permutation(w) for w in np.split(z, starts[1:])])
    x = hidden[~hold]
    center = x.mean(0)
    std = x.std(0).clip(min=1e-5)
    x = ((x - center) / std).clip(-8, 8)

    metadata = json.loads((MAIN / "seed-666/run.json").read_text())["pretraining"]
    pos = np.searchsorted(metadata["position_upper_bounds"], rank_fit["pos"].to_numpy())
    offset = rank_fit["raw"].to_numpy() + np.asarray(metadata["position_bias"], dtype=np.float32)[pos]
    randomized, values = load_part(CACHE, "validation")
    fit_mask = randomized["timestamp"].to_numpy() <= FIT_END
    tune, held = randomized.filter(fit_mask), randomized.filter(~fit_mask)
    x_tune = ((values[fit_mask] - center) / std).clip(-8, 8)
    order = held.select(KEYS).with_row_index("row").sort(KEYS)["row"].to_numpy()
    x_held = ((values[~fit_mask][order] - center) / std).clip(-8, 8)
    held = held[order]
    expected, meta = raw_validation(VAL / "impressions")
    if not expected.select(*KEYS, "target").equals(held.select(pl.col(KEYS).cast(pl.Int64), "target")):
        raise ValueError("Frozen validation cache does not align with official labels")
    seeds = [checked_validation(MAIN / f"seed-{s}/validation_predictions.parquet", expected) for s in (666, 42, 2026)]
    baseline = independent_ensemble(seeds)
    feed, item = (expected[k].to_numpy() for k in KEYS)
    summed = sum(ordinal(feed, item, a["score"].to_numpy()) for a in seeds)
    estimates, metrics = {}, {"r02": metrics_for(meta, expected, baseline)}
    for name, weight, target in (("uniform", np.zeros_like(z), False), ("partition", z, False), ("both", z, True), ("shuffled", shuffle, True)):
        prior, info = source_readout(x, offset, importance_loss(rank_fit, weight, target_weight=target))
        adapted, _, details = fit(tune, x_tune, tune["raw"].to_numpy(), prior=prior)
        individual = ordinal(feed, item, held["raw"].to_numpy() + x_held @ adapted)
        metrics[name] = metrics_for(meta, expected, individual)
        metrics[f"{name}_blend"] = metrics_for(meta, expected, ordinal(feed, item, summed + individual))
        estimates[name] = {"source": info, "target": details}
        print(json.dumps({"fitted": name, **details}), flush=True)
    per = meta.with_columns(*(pl.Series(k, v) for k, v in metrics.items()))
    pairs = [(f"{arm}{ext}", f"{base}{ext}") for ext in ("", "_blend") for arm, base in (("both", "uniform"), ("both", "shuffled"), ("partition", "uniform"))]
    pairs += [(f"{a}_blend", "r02") for a in estimates]
    slices = {name: {f"{a}_vs_{b}": record(per.filter(pl.col("tuning") == early), b, a) for a,b in pairs}
              for name, early in (("tuning", True), ("late", False))}
    output.write_text(json.dumps({"domain_shards": shards, "matching": matching, "source_fit_feeds": rank_fit["feed_id"].n_unique(),
                                 "optimization": estimates, "comparisons": slices}, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
