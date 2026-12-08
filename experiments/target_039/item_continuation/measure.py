"""Transfer a witness of future aggregate listing exposure from older production data."""

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.special import xlogy
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.target_039.new_signal.positive_regimes import (
    FIT_END,
    PREPARED,
    R02,
    TUNE_END,
    design,
    load_frame,
    ordinal,
    paired_bootstrap,
    per_feed_ndcg,
    score_frame,
)
from experiments.target_039.strong_supervision.measure import objective

SEED = 20261119
DAY = 86400
WINDOW_END = 21 * 3600
ITEM = ("item_id", "category_id")
KEYS = ("feed_id", "item_id")
TEACHER = (
    "category_id", "f1", "f2", "f3", "f4", "f5",
    "embedding_cosine", "embedding_missing",
    "history_cosine_max", "history_cosine_mean", "feed_size", "feed_category_count",
    *(f"f{i}_feed_{spec}" for i in range(1, 6) for spec in ("rank", "diff")),
)
MATCH = ("category_id", "day", "support_bin", "recent_fraction_bin")
COMMON = dict(
    num_threads=4, deterministic=True, force_col_wise=True, seed=SEED, verbosity=-1, metric="None",
)


def cohorts():
    paths = sorted((PREPARED / "train").glob("*.parquet"))
    if len(paths) != 64:
        raise ValueError("Expected 64 prepared production shards")
    timeline = (
        pl.scan_parquet(paths)
        .select("feed_id", "timestamp", *ITEM)
        .filter((pl.col("item_id") > 0) & (pl.col("category_id") > 0))
        .with_columns((pl.col("timestamp") // DAY).alias("day"))
    )
    second = pl.col("timestamp") % DAY
    days = (
        timeline.group_by("day")
        .agg(second.min().alias("first_s"), second.max().alias("last_s"))
        .filter((pl.col("first_s") <= 3600) & (pl.col("last_s") >= WINDOW_END))
        .sort("day").select("day").collect().to_series().to_numpy()
    )
    contiguous = max(np.split(days, np.flatnonzero(np.diff(days) != 1) + 1), key=len)
    if len(contiguous) < 8:
        raise ValueError("Insufficient consecutive production dates for disjoint horizons")
    first, last = map(int, (contiguous[0], contiguous[-1]))
    source = timeline.filter(pl.col("day").is_between(first, last) & (second < WINDOW_END))
    by_day = (
        source.group_by(*ITEM, "day").agg(pl.col("feed_id").n_unique().alias("count"))
        .with_columns(pl.col("count").sum().over(ITEM).alias("total"))
        .filter(pl.col("total") >= 9).drop("total").collect()
    )
    keys = [*ITEM, "day"]
    eligible = by_day.filter(pl.col("day").is_between(first + 2, last - 2)).select(keys)
    for offset, label in ((1, "past1"), (2, "past2"), (-1, "future1"), (-2, "future2")):
        other = by_day.select(
            *ITEM, (pl.col("day") + offset).alias("day"), pl.col("count").alias(label)
        )
        eligible = eligible.join(other, on=keys, how="left", validate="1:1")
        if offset == 2:
            eligible = eligible.filter(
                (pl.col("past1") > 0)
                & (pl.col("past2") > 0)
                & ((pl.col("past1") + pl.col("past2")) >= 8)
            )
    eligible = eligible.with_columns(
        ((pl.col("future1").fill_null(0) + pl.col("future2").fill_null(0)) == 0)
        .cast(pl.Int8)
        .alias("outcome"),
        (pl.col("past1") + pl.col("past2")).alias("prior_count"),
    ).select(*keys, "outcome", "prior_count", "past1")
    print("Eligible listing days", len(eligible), "calendar range", first, last, flush=True)

    columns = list(dict.fromkeys(("feed_id", "timestamp", "pos", *ITEM, *TEACHER)))
    anchors = (
        pl.scan_parquet(paths).select(columns)
        .with_columns((pl.col("timestamp") // DAY).alias("day"))
        .filter(second < WINDOW_END)
        .join(eligible.lazy(), on=keys, how="inner", validate="m:1")
        .sort("timestamp", "feed_id", "pos").unique(keys, keep="first", maintain_order=True)
        .with_columns(
            pl.sum_horizontal(
                [(pl.col("prior_count") > b).cast(pl.UInt8)
                 for b in (10, 14, 20, 32, 52, 84)]
            ).alias("support_bin"),
            pl.sum_horizontal(
                [(pl.col("past1") / pl.col("prior_count") > b).cast(pl.UInt8)
                 for b in (0.35, 0.65)]
            ).alias("recent_fraction_bin"),
            (pl.col("item_id").hash(seed=SEED) % 5).alias("item_fold"),
        )
        .collect()
    )
    cut = last - 5
    train = anchors.filter((pl.col("day") <= cut) & (pl.col("item_fold") != 0))
    held = anchors.filter((pl.col("day") >= cut + 3) & (pl.col("item_fold") == 0))
    if train.is_empty() or held.is_empty():
        raise ValueError("Both production fit and held cohorts must have eligible listings")
    if train["day"].max() + 2 >= held["day"].min():
        raise ValueError("Auxiliary outcome horizon overlaps evaluation anchors")
    if held["day"].max() + 2 > last:
        raise ValueError("Some held outcomes lack complete follow-up windows")
    if set(train["item_id"]) & set(held["item_id"]):
        raise ValueError("The production fit and held cohorts must have disjoint listing IDs")
    min_hold = held["day"].min()
    max_hold = held["day"].max()
    report = {
        "eligible_item_days": len(anchors),
        "eligible_zero_followup_rate": float(anchors["outcome"].mean()),
        "fit_before_balance": len(train),
        "held_before_balance": len(held),
        "fit_zero_followup_rate": float(train["outcome"].mean()),
        "held_zero_followup_rate": float(held["outcome"].mean()),
        "fit_day_cutoff": cut,
        "held_day_range": [min_hold, max_hold],
        "first_sample_day": first,
        "last_sample_day": last,
    }
    return train, held, report


def balance(frame, rng):
    """Retain balanced case/control item-days within each exposure stratum."""
    parts = []
    false = []
    for cell in frame.sort([*MATCH, "item_id"]).partition_by(MATCH, maintain_order=True):
        outcome = cell["outcome"].to_numpy()
        zero = np.flatnonzero(outcome == 0)
        one = np.flatnonzero(outcome == 1)
        quota = min(len(zero), len(one))
        if quota <= 0:
            continue
        indexes = np.r_[rng.permutation(zero)[:quota], rng.permutation(one)[:quota]]
        parts.append(cell[indexes])
        false.append(rng.permutation(outcome[indexes]))
    return pl.concat(parts), np.concatenate(false)


def accuracy_metrics(y, p):
    p = np.clip(p, 1e-10, 1 - 1e-10)
    n = y.sum()
    auc = (rankdata(p)[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
    return {
        "auc": float(auc),
        "logloss": float(-np.mean(xlogy(y, p) + xlogy(1 - y, 1 - p))),
        "accuracy": float(np.mean((p > 0.5) == y)),
    }


def train_teacher():
    train, held, report = cohorts()
    print(report, flush=True)
    rng = np.random.default_rng(SEED)
    train, placebo = balance(train, rng)
    held, _ = balance(held, rng)
    input_data = train.select(TEACHER).to_numpy(order="c")
    eval_data = held.select(TEACHER).to_numpy(order="c")
    labels = train["outcome"].to_numpy()
    held_target = held["outcome"].to_numpy()
    report.update(fit_balanced=len(train), held_balanced=len(held),
                  held_unique_items=held["item_id"].n_unique(), held={})
    params = dict(COMMON, objective="binary", num_leaves=31, min_data_in_leaf=128,
                  learning_rate=0.06, lambda_l2=5.0, max_bin=63)
    models = {}
    for name, outcome in (("actual", labels), ("permuted", placebo)):
        training = lgb.Dataset(input_data, label=outcome, categorical_feature=[0])
        model = lgb.train(params, training, num_boost_round=96)
        models[name] = model
        report["held"][name] = accuracy_metrics(held_target, model.predict(eval_data, num_threads=4))
    report["held"]["constant"] = accuracy_metrics(held_target, np.full(len(held), .5))
    return models, report


def readout(models, last_sample_day):
    frame, raw = load_frame()
    if last_sample_day * DAY + WINDOW_END >= frame["timestamp"].min():
        raise ValueError("Production outcome data overlaps randomized evaluation")
    prepared = pl.read_parquet(sorted((PREPARED / "val").glob("*.parquet")),
                              columns=[*KEYS, *TEACHER]).sort(KEYS)
    if not prepared.select(KEYS).equals(frame.select(KEYS)):
        raise ValueError("Teacher features mismatch official evaluation keys")
    data = design(frame, raw)
    old = data["times"] <= FIT_END
    fit = old[data["row_group"]]
    sizes = data["groups"][old]
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    label = data["candidate_labels"]
    target = label[fit] / np.repeat(np.add.reduceat(label[fit], starts), sizes)
    anchor = data["anchor"]
    teacher = prepared.select(TEACHER).to_numpy(order="c")
    matrix = np.column_stack((data["matrix"], teacher)).astype(np.float32)
    params = dict(COMMON, objective=objective(anchor[fit], target, starts, sizes),
                  num_leaves=15, min_data_in_leaf=256, learning_rate=.035,
                  lambda_l2=6.0, max_bin=63)
    reference = score_frame(R02 / "ensemble-validation.parquet", frame.filter(~fit)).to_numpy()
    np.testing.assert_array_equal(reference, data["exact_r02"][~fit])
    feed, item = data["keys"]
    width = data["groups"][data["row_group"]]
    f, i, y = feed[~fit], item[~fit], label[~fit]
    metrics = {"r02": per_feed_ndcg(f, y, reference)[1]}
    inputs = {"base": matrix}
    for name, model in models.items():
        prior = model.predict(teacher, num_threads=4)
        rank = ordinal(feed, item, prior)
        inputs[name] = np.column_stack((matrix, prior, (rank - .5) / width)).astype(np.float32)
    for name, features in inputs.items():
        train = lgb.Dataset(features[fit], label=np.zeros(int(fit.sum()), np.float32))
        model = lgb.train(params, train, num_boost_round=64)
        score = anchor[~fit] + model.predict(features[~fit], num_threads=4)
        metrics[name] = per_feed_ndcg(f, y, ordinal(f, i, score))[1]
        print("fit readout", name, flush=True)
    users, time = data["users"][~old], data["times"][~old]
    waves = (("early", time <= TUNE_END), ("late", time > TUNE_END))
    if [int(old.sum()), *(int(mask.sum()) for _, mask in waves)] != [7543, 2069, 4811]:
        raise ValueError("Unexpected randomized split sizes")
    return {
        name: {
            "feeds": int(mask.sum()),
            "ndcg": {arm: float(v[mask].mean()) for arm, v in metrics.items()},
            "delta": {
                f"actual_minus_{arm}": paired_bootstrap(
                    (metrics["actual"] - metrics[arm])[mask], users[mask]
                )
                for arm in ("base", "permuted", "r02")
            },
        }
        for name, mask in waves
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination for the results JSON")
    args = parser.parse_args()
    models, report = train_teacher()
    print("P test", report, flush=True)
    randomized = readout(models, report["last_sample_day"])
    result = {"production": report, "randomized": randomized}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
