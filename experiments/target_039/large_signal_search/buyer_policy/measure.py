"""Test persistence of order across different displays to the same buyer."""
import json
from pathlib import Path

import numpy as np
import polars as pl
import lightgbm as lgb
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "position_permutation"
CACHE = Path("/tmp/avito-buyer-policy-features-54.parquet")
FIELDS = ["feed_id", "user_id", "timestamp", "size", "rho", "central80", "observed_pit", "random_central80"]


def pairs():
    first = pl.read_parquet(SOURCE / "per_feed.parquet").filter(pl.col("informative"))
    extra = pl.read_parquet(SOURCE / "expand120" / "roster.parquet").filter(pl.col("added_shard") & pl.col("rho").is_finite())
    source = pl.concat([part.select(FIELDS) for part in [first, extra]]).filter(pl.col("user_id") > 0)
    assert source.height == source["feed_id"].n_unique()
    names = [c for c in FIELDS if c != "user_id"]
    return (source.sort("user_id", "timestamp", "feed_id").group_by("user_id").agg(
        *[pl.col(c).first().alias("a_" + c) for c in names],
        *[pl.col(c).last().alias("b_" + c) for c in names])
        .filter(pl.col("a_timestamp") < pl.col("b_timestamp")).sort("user_id"))


def features(cohort):
    ids = pl.concat([cohort["a_feed_id"].rename("feed_id"), cohort["b_feed_id"].rename("feed_id")]).unique()
    if not CACHE.exists():
        rows = []
        paths = json.loads(Path("/tmp/avito-prospective-choices/inventory.json").read_text())
        for path in paths.values():
            found = pl.read_parquet(path, columns=["feed_id"]).filter(pl.col("feed_id").is_in(ids.implode()))
            if found.is_empty():
                continue
            n = pl.col("pos").list.len()
            features = [pl.col("pos").list.max().alias("end_pos"), pl.col("pos").list.min().alias("first_pos"),
                        pl.col("category_id").list.n_unique().alias("categories")]
            for c in range(54):
                features.append((pl.col("category_id").list.eval((pl.element() == c).cast(pl.Float32)).list.sum() / n).alias(f"frac_cat{c}"))
            for f in ["f1", "f2", "f3", "f4", "f5"]:
                lst = pl.col(f).list
                features.extend([lst.mean().alias(f + "_mean"), lst.std().alias(f + "_std"),
                                 lst.n_unique().alias(f + "_unique")])
            rows.append(pl.scan_parquet(path).filter(pl.col("feed_id").is_in(found["feed_id"].implode())).select("feed_id", "item_id", *features).collect())
        data = pl.concat(rows)
        assert data.height == len(ids)
        data.write_parquet(CACHE)
    info = pl.read_parquet(CACHE)
    assert set(ids) == set(info["feed_id"])
    for side in ["a_", "b_"]:
        cohort = cohort.join(info.rename({c: side + c for c in info.columns}), on=side + "feed_id", validate="1:1")
    return cohort.with_columns(pl.col("a_item_id").list.set_intersection("b_item_id").list.len().alias("overlap"),
                               (pl.col("b_timestamp")-pl.col("a_timestamp")).alias("gap")).drop("a_item_id", "b_item_id")


def permuted_order(order, sizes, mask, seed):
    out = order.copy()
    rng = np.random.default_rng(seed)
    groups = np.digitize(sizes, [12, 24, 36, 51, 80, 120, 160, 210, 300])
    for group in np.unique(groups):
        idx = np.flatnonzero((groups == group) & mask)
        out[idx] = order[rng.permutation(idx)]
    return out


def evaluate(z, target):
    z = z.sort("b_timestamp", "user_id")
    boundary = z["b_timestamp"][z.height * 2 // 3]
    fit = z["b_timestamp"].to_numpy() < boundary
    independent = ~fit
    nums = [c for c in z.columns if not any(s in c for s in ["feed_id", "user_id", "rho", "central80", "observed_pit"])]
    X = z.select(nums).to_numpy().astype(float)
    X[~np.isfinite(X)] = np.nan
    order = z.select("a_rho", "a_central80", "a_observed_pit").to_numpy().astype(float)
    placebo = permuted_order(order, z["a_size"].to_numpy(), fit, 731)
    placebo = permuted_order(placebo, z["a_size"].to_numpy(), independent, 791)
    variants = {"composition": X, "own_previous_order": np.column_stack((X, order)),
                "length_matched_donor": np.column_stack((X, placebo))}
    y = z[target].to_numpy().astype(float)
    scores = {}
    preds = {}
    for name, data in variants.items():
        model = lgb.train(dict(objective="binary", num_leaves=9, lambda_l2=8, learning_rate=.06,
                               min_data_in_leaf=50, seed=47, verbosity=-1, num_threads=2,
                               deterministic=True, force_col_wise=True), lgb.Dataset(data[fit], y[fit]), num_boost_round=80)
        prob = model.predict(data[independent], num_threads=2)
        preds[name] = prob
        top = np.argsort(-prob, kind="stable")[:len(prob)//4]
        truth = y[independent].astype(bool)
        pos = int(truth.sum())
        auc = (rankdata(prob)[truth].sum() - pos*(pos+1)/2) / (pos*np.count_nonzero(~truth))
        scores[name] = dict(log_loss=float(-np.mean(np.where(truth, np.log(prob), np.log1p(-prob)))),
                            brier=float(np.mean((prob-truth)**2)), auc=float(auc),
                            positive_fraction_top_quarter=float(np.mean(truth[top])))
    raw = {}
    for v in [False, True]:
        mask = independent & (order[:, 1] == v)
        raw[str(v)] = dict(n=int(mask.sum()), probability=float(y[mask].mean()),
                           residual=float(np.mean((y[independent]-preds["composition"])[mask[independent]])))
    return dict(fit=int(fit.sum()), held=int(independent.sum()), cutoff=int(boundary), held_prevalence=float(y[independent].mean()), scores=scores, observed_by_previous_central=raw)


if __name__ == "__main__":
    frame = features(pairs())
    strict = frame.filter(pl.col("overlap") == 0)
    result = {"pairs": frame.height, "disjoint_offers": strict.height,
              "observed": evaluate(strict, "b_central80"), "randomized_positive_control_null": evaluate(strict, "b_random_central80")}
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps(result))
