"""Estimate incremental ranking signal from matched users' past production feeds."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from collect import RAW, VAL, OUT, raw_feeds

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [
    str(ROOT / "research/semantic_ids_20261118"),
    str(ROOT / "experiments/neural_fulltrain_20261117"),
    str(ROOT / "experiments/neural_hypotheses_20261117"),
]
from compare import KEYS, SEEDS, ordinal, per_feed_ndcg
from joint_analysis import paired_statistics
from quantize import load_vectors, unit

R02 = Path("/tmp/avito-fulltrain/results/train-r02")
OOF = Path("/tmp/avito-fulltrain/hypothesis-results/hypotheses-r02/h1")
FIT_END, TUNE_END = 1790110848, 1790233728
ITEM_FEATURES = (
    "log_observed", "log_early_observed", "log_positive", "last_exposure",
    "category_lift", "positive_cosine_mean", "positive_cosine_peak",
    "same_category_positive_mean", "matched_cosine_contrast",
)


def read_profiles(path):
    tables = defaultdict(list)
    source = pl.read_parquet(path).select(
        "user_id", "timestamp", "item_id", "category_id", "pos", "target", "item_id__embedding_idx"
    )
    for user, time, *arrays in source.iter_rows():
        typed = [np.asarray(a, dtype=np.int32) for a in arrays]
        tables[user].append((time, *typed))
    return tables


def user_prior(records):
    inspected = defaultdict(lambda: [0, 0, 0, 0])
    category_seen = np.zeros(128, np.float64)
    category_positive = np.zeros(128, np.float64)
    positives, categories, pair_pos, pair_neg = [], [], [], []
    for time, items, cats, pos, target, vectors in records:
        for item, position, label in zip(items, pos, target):
            info = inspected[int(item)]
            info[0] += 1
            info[1] += position < 32
            info[2] += label
            info[3] = time
        np.add.at(category_seen, cats, 1.0 / np.log2(pos + 2))
        np.add.at(category_positive, cats, target)
        for idx in np.flatnonzero((target == 1) & (vectors >= 0)):
            positives.append(vectors[idx])
            categories.append(cats[idx])
            negative = np.flatnonzero((target == 0) & (cats == cats[idx]) & (vectors >= 0))
            if not len(negative):
                continue
            close = negative[np.argsort(np.abs(pos[negative] - pos[idx]), kind="stable")[:2]]
            pair_pos.extend([vectors[idx]] * len(close))
            pair_neg.extend(vectors[close])
    positive_indices = np.asarray(positives, dtype=np.int64)
    paired = np.asarray([pair_pos, pair_neg], dtype=np.int64)
    return inspected, category_seen, category_positive, positive_indices, np.asarray(categories), paired


def candidate_features(items, cats, indices, time, prior, old_vectors, current_vectors):
    inspected, category_seen, category_positive, positive_indices, categories, paired = prior
    exposures = np.array([inspected.get(int(i), (0, 0, 0, 0)) for i in items], dtype=np.float64)
    age = np.where(exposures[:, 0] > 0, 1.0 / (1.0 + (time - exposures[:, 3]) / 86400), 0)
    avg_rate = (category_positive.sum() + 1) / (category_seen.sum() + 20)
    lift = np.log((category_positive[cats] + 10 * avg_rate) / (category_seen[cats] + 10) / avg_rate)
    c = np.zeros((len(items), 128), dtype=np.float32)
    valid = indices >= 0
    c[valid] = unit(current_vectors[indices[valid]])
    dense = np.zeros((len(items), 4), dtype=np.float32)
    if len(positive_indices):
        p = unit(old_vectors[positive_indices])
        similarities = c @ p.T
        dense[:, 0] = similarities.mean(axis=1)
        dense[:, 1] = similarities.max(axis=1)
        matching = (cats[:, None] == categories).astype(np.float32)
        dense[:, 2] = (similarities * matching).sum(axis=1) / matching.sum(axis=1).clip(min=1)
    if paired.shape[1]:
        positive, negative = (unit(old_vectors[i]).mean(axis=0) for i in paired)
        dense[:, 3] = c @ (positive - negative)
    return np.column_stack((np.log1p(exposures[:, :3]), age, lift, dense)).astype(np.float32)


def feature_table(profiles, root, calculate):
    columns = ["feed_id", "user_id", "timestamp", "item_id"]
    extra = ["category_id", "item_id__embedding_idx", "target"]
    source = raw_feeds(root).select(*columns, *(extra if calculate else [])).sort("feed_id").collect()
    seen = {u for u in source["user_id"] if u in profiles}
    if not calculate:
        return {
            "feeds": len(source),
            "covered_feeds": sum(u in seen for u in source["user_id"]),
            "distinct_covered_users": len(seen),
        }
    priors = {u: user_prior(profiles[u]) for u in seen}
    old_vectors = load_vectors(RAW / "train")
    current_vectors = load_vectors(root)
    parts = []
    for feed, user, time, items, cats, indices, target in source.iter_rows():
        size = len(items)
        active = user in priors
        attributes = (
            candidate_features(items, np.asarray(cats), np.asarray(indices), time,
                               priors[user], old_vectors, current_vectors)
            if active else np.zeros((size, len(ITEM_FEATURES)), dtype=np.float32)
        )
        parts.append(attributes)
    metrics = np.concatenate(parts)
    out = source.select("feed_id", "user_id", "timestamp", "item_id", "target").with_columns(
        pl.col("item_id").list.len().alias("n")
    )
    out = out.with_columns(
        pl.col("user_id").is_in(pl.Series(sorted(seen)).implode()).alias("active")
    ).explode("item_id", "target")
    return out.with_columns(
        [pl.Series(name, metrics[:, i]) for i, name in enumerate(ITEM_FEATURES)]
    ).sort(KEYS)


def scores(features, fit):
    paths = (
        [OOF / f"oof_nn_seed-{s}.parquet" for s in SEEDS] if fit
        else [R02 / f"seed-{s}/validation_predictions.parquet" for s in SEEDS]
    )
    keys = features.select(*KEYS, "target")
    labels = features["target"].to_numpy()
    feed, item = (keys[k].to_numpy() for k in KEYS)
    raw_ranks = []
    for path in paths:
        data = pl.read_parquet(path).sort(KEYS)
        if not data.select(keys.columns).equals(keys):
            raise ValueError(f"Different keys or binary labels in {path}")
        raw_ranks.append(ordinal(feed, item, data["score"].to_numpy()))
    combined = np.mean(raw_ranks, axis=0)
    pct = combined / features["n"].to_numpy()
    extra = np.column_stack([features[name].to_numpy() for name in ITEM_FEATURES])
    baseline = np.column_stack([pct, pct**4])
    return ordinal(feed, item, combined), baseline, extra


def fit_model(X, target, feed, offset):
    _, starts, sizes = np.unique(feed, return_index=True, return_counts=True)
    count = np.add.reduceat(target, starts)
    importance = target / np.repeat(count.clip(min=1), sizes)
    pos_groups = count > 0
    features = X.astype(np.float64)

    def optimize(beta):
        logits = offset + features @ beta
        maxima = np.maximum.reduceat(logits, starts)
        relative = logits - np.repeat(maxima, sizes)
        numer = np.exp(relative)
        denom = np.add.reduceat(numer, starts)
        logp = relative - np.repeat(np.log(denom), sizes)
        err = numer / np.repeat(denom, sizes) * np.repeat(pos_groups, sizes) - importance
        penalty = 0.02
        loss = -np.dot(importance, logp) / pos_groups.sum() + penalty * (beta @ beta) / 2
        grad = features.T @ err / pos_groups.sum() + penalty * beta
        return loss, grad

    result = minimize(optimize, np.zeros(X.shape[1]), method="L-BFGS-B", jac=True)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def main(prior=OUT / "prior-feeds.parquet"):
    profiles = read_profiles(prior)
    all_val = feature_table(profiles, VAL, True)
    fit = all_val.filter(pl.col("timestamp") <= FIT_END)
    val = all_val.filter(pl.col("timestamp") > FIT_END)
    n_feed = [fit["feed_id"].n_unique(), val["feed_id"].n_unique()]
    if n_feed != [7543, 6880]:
        raise ValueError("Unexpected randomized split")
    _, fit_base, fit_extra = scores(fit, True)
    reference, val_base, val_extra = scores(val, False)
    official = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(KEYS)
    if not np.array_equal(reference, official["score"].to_numpy()):
        raise ValueError("r02 baseline ranks did not replay")
    active_fit = fit["active"].to_numpy()
    active_val = val["active"].to_numpy()
    effects = {}
    diagnostics = {}
    for arm in ("control", "user_prior"):
        extra = arm == "user_prior"
        X_fit = np.column_stack((fit_base, fit_extra)) if extra else fit_base
        X_val = np.column_stack((val_base, val_extra)) if extra else val_base
        scale = X_fit[active_fit].std(axis=0).clip(min=0.05)
        beta = fit_model(
            X_fit[active_fit] / scale, fit["target"].to_numpy()[active_fit],
            fit["feed_id"].to_numpy()[active_fit], 3 * fit_base[active_fit, 0],
        )
        point = np.where(active_val, 3 * val_base[:, 0] + (X_val / scale) @ beta, reference)
        effects[arm] = point
        diagnostics[arm] = {"coefficient": (beta / scale).tolist()}
    feeds, items, targets = (val[name].to_numpy() for name in ("feed_id", "item_id", "target"))
    ids, baseline_score = per_feed_ndcg(feeds, targets, reference)
    results = {"coverage_test": feature_table(profiles, RAW / "test", False), "arms": diagnostics}
    by_feed = val.select("feed_id", "timestamp", "user_id", "active").unique().sort("feed_id")
    np.testing.assert_array_equal(ids, by_feed["feed_id"].to_numpy())
    scores_by_feed = {}
    for arm, point in effects.items():
        order = ordinal(feeds, items, point)
        scores_by_feed[arm] = per_feed_ndcg(feeds, targets, order)[1]
    metadata = by_feed.with_columns(
        pl.when(pl.col("user_id") > 0).then(pl.col("user_id").cast(pl.Int64))
        .otherwise(-pl.col("feed_id").cast(pl.Int64) - 1).alias("cluster")
    )
    clusters = metadata["cluster"].to_numpy()
    covered = metadata["active"].to_numpy()
    early = metadata["timestamp"].to_numpy() <= TUNE_END
    for split, mask in (("tune", early), ("late", ~early)):
        split_rows = np.isin(feeds, ids[mask])
        results[split] = {
            "feeds": int(mask.sum()),
            "covered_feeds": int((covered & mask).sum()),
            "repeat_candidate_rows": int(((val["log_observed"].to_numpy() > 0) & split_rows).sum()),
            "prior_positive_candidate_rows": int(((val["log_positive"].to_numpy() > 0) & split_rows).sum()),
            "control_vs_r02": paired_statistics((scores_by_feed["control"] - baseline_score)[mask], clusters[mask]),
            "user_prior_vs_r02": paired_statistics((scores_by_feed["user_prior"] - baseline_score)[mask], clusters[mask]),
            "user_prior_vs_control": paired_statistics(
                (scores_by_feed["user_prior"] - scores_by_feed["control"])[mask], clusters[mask]
            ),
        }
    (HERE / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    prior.parent.mkdir(parents=True, exist_ok=True)
    all_val.write_parquet(prior.parent / "validation-features.parquet")
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, default=OUT / "prior-feeds.parquet")
    args = parser.parse_args()
    main(args.prior)
