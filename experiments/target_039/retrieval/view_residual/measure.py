"""Evaluate query-dependent numeric deviations from train-only listing profiles."""

import importlib.util
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "retrieval_common", HERE.parent / "measure.py"
)
common = importlib.util.module_from_spec(spec)
spec.loader.exec_module(common)

KEYS = common.KEYS
NUMERIC = tuple(f"f{i}" for i in range(1, 6))
DYNAMIC = NUMERIC[:3]


def groups():
    f4 = (pl.col("f4") * 8).floor().clip(0, 7).cast(pl.Int32)
    f5 = (pl.col("f5") * 8).floor().clip(0, 7).cast(pl.Int32)
    return (pl.col("category_id").cast(pl.Int32) * 64 + f4 * 8 + f5).alias("cell")


def scans(root, has_labels):
    cols = (*KEYS, "user_id", "timestamp", "category_id", *NUMERIC)
    values = ("item_id", "category_id", *NUMERIC)
    if has_labels:
        cols, values = (*cols, "target"), (*values, "target")
    return (
        pl.scan_parquet(sorted((root / "impressions").glob("*.parquet")))
        .select(cols)
        .explode(values)
        .with_columns(groups())
    )


def moments(frame, group):
    return frame.group_by(group).agg(
        pl.len().alias("n"),
        *[pl.col(x).mean().alias(f"{x}_m") for x in DYNAMIC],
        *[(pl.col(x) ** 2).mean().alias(f"{x}_q") for x in DYNAMIC],
    )


def bank(candidates):
    source = scans(common.TRAIN, False)
    if (
        source.select(pl.col("timestamp").max()).collect().item()
        >= candidates["timestamp"].min()
    ):
        raise ValueError("Listing profiles must precede the evaluation data")
    broad = moments(source, "cell").collect().sort("cell")
    candidate_ids = candidates["item_id"]
    valid = candidate_ids.filter(candidate_ids > 0).unique().sort()
    rows = (
        source.filter(pl.col("item_id").is_in(valid.implode()))
        .group_by("item_id")
        .agg(
            pl.len().alias("n"),
            *[pl.col(x).mean().alias(f"{x}_m") for x in DYNAMIC],
            *[(pl.col(x) ** 2).mean().alias(f"{x}_q") for x in DYNAMIC],
            pl.col("cell").mode().min().alias("typical_cell"),
        )
        .collect()
        .sort("item_id")
    )
    mm = [f"{x}_{stat}" for x in DYNAMIC for stat in ("m", "q")]
    supported = rows["n"].to_numpy()
    strata = rows["typical_cell"].to_numpy() * 32 + np.floor(np.log2(supported)).astype(
        np.int32
    )
    rng = np.random.default_rng(96)
    indices = np.arange(len(rows), dtype=np.int32)
    for group in np.unique(strata):
        match = np.flatnonzero(strata == group)
        indices[match] = rng.permutation(match)
    null = rows[indices].select(mm).rename({key: f"fake_{key}" for key in mm})
    broad_m = broad.select(mm).to_numpy()
    n = broad["n"].to_numpy().astype(np.float64)
    average = ((broad_m * n[:, None]).sum(0) / n.sum()).astype(np.float32)
    smoothed = ((broad_m * n[:, None] + 200 * average) / (n[:, None] + 200)).astype(
        np.float32
    )
    broad = pl.DataFrame(
        {
            "cell": broad["cell"],
            **{f"cell_{key}": data for key, data in zip(mm, smoothed.T)},
        }
    )
    return (
        broad,
        rows.hstack(null),
        dict(zip(mm, average.tolist())),
        {
            "cohort_cells": len(broad),
            "past_candidate_ids": len(rows),
            "past_rows": int(n.sum()),
            "fraction_of_past_profiles_shuffled": float(
                np.mean(indices != np.arange(len(rows)))
            ),
        },
    )


def construct_data():
    val = scans(common.VAL, True).collect().sort(KEYS)
    broad, exact, defaults, info = bank(val)
    raw = (
        val.join(broad, on="cell", how="left", validate="m:1")
        .join(exact.drop("typical_cell"), on="item_id", how="left", validate="m:1")
        .with_columns(
            pl.col("n").fill_null(0).cast(pl.Float32),
            *(
                pl.col(f"cell_{name}").fill_null(default)
                for name, default in defaults.items()
            ),
        )
        .sort(KEYS)
    )
    baseline = [*NUMERIC, "category_id", "n", "feed_size", "category_size"]
    frame = raw.with_columns(
        pl.len().over("feed_id").alias("feed_size"),
        pl.len().over("feed_id", "category_id").alias("category_size"),
        *[pl.col(x).mean().over("feed_id").alias(f"{x}_feed_mean") for x in NUMERIC],
        *[
            pl.col(x).std(ddof=0).over("feed_id").alias(f"{x}_feed_std")
            for x in NUMERIC
        ],
        *[
            pl.col(x).rank("average").over("feed_id").alias(f"{x}_rank")
            for x in NUMERIC
        ],
        *[
            pl.col(x)
            .rank("average")
            .over("feed_id", "category_id")
            .alias(f"{x}_rank_cat")
            for x in DYNAMIC
        ],
    ).with_columns(
        *[
            (pl.col(f"{x}_rank") / pl.col("feed_size")).alias(f"{x}_rank")
            for x in NUMERIC
        ],
        *[
            (pl.col(f"{x}_rank_cat") / pl.col("category_size")).alias(f"{x}_rank_cat")
            for x in DYNAMIC
        ],
    )
    baseline += [f"{x}_{t}" for x in NUMERIC for t in ("feed_mean", "feed_std", "rank")]
    baseline += [f"{x}_rank_cat" for x in DYNAMIC]
    real_features, placebo_features = [], []
    residuals = []
    for prefix, source, names in (
        ("cohort", "cell_", baseline),
        ("identity", "", real_features),
        ("shuffled", "fake_", placebo_features),
    ):
        for f in DYNAMIC:
            broad_mu, broad_q = pl.col(f"cell_{f}_m"), pl.col(f"cell_{f}_q")
            mu = (
                (pl.col(f"{source}{f}_m").fill_null(0) * pl.col("n") + 8 * broad_mu)
                / (pl.col("n") + 8)
                if prefix != "cohort"
                else broad_mu
            )
            q = (
                (pl.col(f"{source}{f}_q").fill_null(0) * pl.col("n") + 8 * broad_q)
                / (pl.col("n") + 8)
                if prefix != "cohort"
                else broad_q
            )
            column = f"{prefix}_{f}"
            residuals.append(
                ((pl.col(f) - mu) / (q - mu**2).clip(lower_bound=0.0009).sqrt())
                .clip(-10, 10)
                .alias(column)
            )
            names.append(column)
    frame = frame.with_columns(residuals)
    fit = frame.filter(pl.col("timestamp") <= common.FIT_END)
    positive = fit.filter(pl.col("target") == 1)
    negative = fit.filter(pl.col("target") == 0)
    orientation = np.array(
        [1.0 if positive[f].mean() > negative[f].mean() else -1.0 for f in DYNAMIC]
    )
    for prefix, names in (
        ("cohort", baseline),
        ("identity", real_features),
        ("shuffled", placebo_features),
    ):
        values = [prefix + "_" + name for name in DYNAMIC]
        match = [
            (orientation[i] * pl.col(value)).rank("average").over("feed_id")
            / pl.col("feed_size")
            for i, value in enumerate(values)
        ]
        agreement = {
            "rank_mean": pl.mean_horizontal(match),
            "rank_min": pl.min_horizontal(match),
            "rank_max": pl.max_horizontal(match),
        }
        frame = frame.with_columns(
            expr.alias(f"{prefix}_{name}") for name, expr in agreement.items()
        )
        names.extend(f"{prefix}_{name}" for name in agreement)
    info["raw_favorable_orientation_in_fit"] = orientation.tolist()
    return (
        frame.select(
            *KEYS,
            "timestamp",
            "user_id",
            "target",
            *baseline,
            *real_features,
            *placebo_features,
        ),
        baseline,
        real_features,
        placebo_features,
        info,
    )


def fit_model(train, val, cols, x_base_train=None, x_base_val=None):
    train_x = train.select(cols).to_numpy().astype(np.float32)
    val_x = val.select(cols).to_numpy().astype(np.float32)
    if x_base_train is not None:
        train_x = np.column_stack([x_base_train, train_x])
        val_x = np.column_stack([x_base_val, val_x])
    train_counts = np.unique(train["feed_id"].to_numpy(), return_counts=True)[1]
    params = {
        "objective": "lambdarank",
        "learning_rate": 0.06,
        "num_leaves": 15,
        "min_data_in_leaf": 192,
        "max_depth": 4,
        "verbosity": -1,
        "num_threads": 4,
        "force_col_wise": True,
        "lambdarank_truncation_level": 20,
        "deterministic": True,
        "seed": 441,
    }
    model = lgb.train(
        params,
        lgb.Dataset(train_x, label=train["target"].to_numpy(), group=train_counts),
        num_boost_round=96,
    )
    return model.predict(val_x)


def measure(frame, baseline, new, permutation):
    train = frame.filter(pl.col("timestamp") <= common.FIT_END)
    val = frame.filter(pl.col("timestamp") > common.FIT_END)
    x, _, _, _ = common.design(train, True, NUMERIC[:1])
    y, r02, start, _ = common.design(val, False, NUMERIC[:1])
    feed, item, target, time, user = (
        val[n].to_numpy() for n in (*KEYS, "target", "timestamp", "user_id")
    )
    prediction = {"r02": common.ordinal(feed, item, r02)}
    old = pl.read_parquet(common.R02 / "ensemble-validation.parquet").sort(KEYS)
    np.testing.assert_array_equal(prediction["r02"], old["score"])
    for name, features in (
        ("control", baseline),
        ("profiles", baseline + new),
        ("permuted", baseline + permutation),
    ):
        prediction[name] = common.ordinal(
            feed, item, fit_model(train, val, features, x[:, :5], y[:, :5])
        )
    standalone = fit_model(train, val, baseline + new)
    prediction["numeric_expert"] = common.ordinal(feed, item, standalone)
    prediction["blend25_numeric"] = common.ordinal(
        feed, item, 0.75 * r02 + 0.25 * prediction["numeric_expert"]
    )
    metrics = {
        name: common.per_feed_ndcg(feed, target, score)[1]
        for name, score in prediction.items()
    }
    oracle = np.maximum.reduce(list(metrics.values()))
    control_oracle = np.maximum.reduce(
        [metrics[name] for name in ("r02", "control", "permuted")]
    )
    profile_oracle = np.maximum(control_oracle, metrics["profiles"])
    clusters = np.where(user[start] > 0, user[start], -feed[start].astype(np.int64) - 1)
    early = time[start] <= common.TUNE_END
    observations = {}
    for name, mask in (("early", early), ("late", ~early)):
        comp = {
            f"{a}_vs_{b}": common.paired_statistics(
                (metrics[a] - metrics[b])[mask], clusters[mask]
            )
            for a, b in (
                ("profiles", "r02"),
                ("profiles", "control"),
                ("profiles", "permuted"),
                ("numeric_expert", "r02"),
                ("blend25_numeric", "r02"),
            )
        }
        outcomes = {k: float(v[mask].mean()) for k, v in metrics.items()}
        pos = val.filter(pl.Series((time <= common.TUNE_END) == (name == "early")))
        observations[name] = {
            "ndcg": outcomes,
            "profiles_coverage": (pos["n"] > 0).mean(),
            "two_or_more_prior_reports": (pos["n"] >= 2).mean(),
            "label_known_oracle_better_than_r02": float(
                (oracle[mask] - metrics["r02"][mask]).mean()
            ),
            "label_known_oracle_increment_of_profiles_to_controls": float(
                (profile_oracle[mask] - control_oracle[mask]).mean()
            ),
            "comparisons": comp,
        }
    return observations


if __name__ == "__main__":
    table, standard, active, shuffled, data = construct_data()
    print(json.dumps(data), flush=True)
    result = measure(table, standard, active, shuffled)
    (HERE / "results.json").write_text(
        json.dumps({"source": data, "validation": result}, indent=2, allow_nan=False)
        + "\n"
    )
    print(json.dumps({name: info["ndcg"] for name, info in result.items()}), flush=True)
