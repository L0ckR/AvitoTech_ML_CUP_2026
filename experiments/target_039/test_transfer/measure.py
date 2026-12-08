"""Evaluate covariate-shift weighting against previous submission differences."""

import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "experiments/target_039/architecture"))
from domain_overlap import TEST, TUNE_END, VALIDATION, fit_origin, origin_probability, summarize


def density_weights(source, target, features):
    rng = np.random.default_rng(666)
    source_folds = rng.permutation(len(source)) % 5
    test_folds = rng.permutation(len(target)) % 5
    source_p = np.empty(len(source), dtype=np.float64)
    test_p = np.empty(len(target), dtype=np.float64)
    for fold in range(5):
        a, b = source_folds == fold, test_folds == fold
        model = fit_origin(source.filter(~a), target.filter(~b), features)
        source_p[a] = origin_probability(model, source.filter(a))
        test_p[b] = origin_probability(model, target.filter(b))
    n, m = len(source), len(target)
    ranks = pl.Series(np.r_[source_p, test_p]).rank("average").to_numpy()
    auc = (ranks[n:].sum() - m * (m + 1) / 2) / (n * m)
    clipped = np.clip(source_p, 1e-8, 1 - 1e-8)
    weight = np.clip(clipped / (1 - clipped), 0.25, 4)
    return weight, {
        "target_feeds": m, "oof_domain_auc": float(auc),
        "effective_val_feeds": float(weight.sum() ** 2 / np.dot(weight, weight)),
        "weight_quantiles": np.quantile(weight, [0, 0.1, 0.5, 0.9, 1]).tolist(),
    }


def paired_weighted(delta, classes, weight, draws):
    values = np.bincount(classes, weights=weight * delta)
    mass = np.bincount(classes, weights=weight)
    replicas = values[draws].sum(axis=1) / mass[draws].sum(axis=1)
    return {"delta_ndcg": float(values.sum() / mass.sum()),
            "ci95": np.quantile(replicas, [0.025, 0.975]).tolist()}


def candidate_deltas(expected):
    solution = ROOT / "solution"
    pid = ROOT / "experiments/sid_next_item/segments/history-val.parquet"
    refs = [
        pl.read_parquet(path).filter(~pl.col("tuning")).sort("feed_id")
        for path in (
            pid, solution / "target-039-objective-expanded/objective-per-feed.parquet",
            solution / "target-039-density/per_feed.parquet",
        )
    ]
    for frame in refs:
        np.testing.assert_array_equal(frame["feed_id"].to_numpy(), expected)
    policy, objective, density = refs
    r02 = policy["r02"].to_numpy()
    for frame in (objective, density):
        np.testing.assert_allclose(frame["r02"].to_numpy(), r02, atol=1e-12, rtol=0)
    active = policy["slate_size"].is_between(51, 119).to_numpy()
    sid = policy["deployment_behavioral"].to_numpy()
    scores = {
        "sid_all": sid, "sid_51_119": np.where(active, sid, r02),
        "expanded": objective["expanded"].to_numpy(),
        "production_control": density["ensemble_control"].to_numpy(),
        "production_weighted": density["ensemble_density"].to_numpy(),
    }
    return {arm: score - r02 for arm, score in scores.items()}, policy["user_cluster"].to_numpy()


def main():
    validation = summarize(sorted(VALIDATION.glob("*.parquet")))
    source = validation.filter(pl.col("timestamp") > TUNE_END).sort("feed_id")
    test = summarize(sorted(TEST.glob("*.parquet"))).sort(["timestamp", "feed_id"])
    features = [k for k in source.columns if k not in ("feed_id", "timestamp")]
    through = test.group_by("timestamp").len().sort("timestamp").with_columns(pl.col("len").cum_sum().alias("total"))
    cutoff = through.sort((pl.col("total") - len(test) * 0.30).abs())[0, "timestamp"]
    deltas, users = candidate_deltas(source["feed_id"].to_numpy())
    _, clusters = np.unique(users, return_inverse=True)
    n = clusters.max() + 1
    rng = np.random.default_rng(666)
    draws = rng.integers(n, size=(5000, n), dtype=np.int32)
    criteria = {
        "unweighted": (np.ones(len(source)), {"target_feeds": len(source)}),
    }
    for name, target in (
        ("complete_test", test),
        ("public_approx", test.filter(pl.col("timestamp") <= cutoff)),
        ("private_approx", test.filter(pl.col("timestamp") > cutoff)),
    ):
        criteria[name] = density_weights(source, target, features)
    output = {"late_feeds": len(source), "approximate_cutoff": cutoff, "estimates": {}}
    for name, (weight, metadata) in criteria.items():
        output["estimates"][name] = {
            **metadata, "vs_r02": {
                arm: paired_weighted(delta, clusters, weight, draws)
                for arm, delta in deltas.items()
            },
        }
    (HERE / "results.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps(output["estimates"]))


if __name__ == "__main__":
    main()
