"""Evaluate cross-user confidence from the same item in strictly earlier slates."""

from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "retrieval"))
from measure import FIT_END, OOF, R02, SEEDS, TUNE_END, VAL, ordinal, paired_statistics, per_feed_ndcg

TEST = Path("/tmp/avito-ml-cup-2026/neural-raw/test")
FULL_PRIOR = Path("/tmp/avito-fulltrain/target-039-results/full-item-039-bundle/item-aggregates.parquet")
KEYS = ["feed_id", "item_id"]
ITEM = ["item_id", "category_id"]
COLUMNS = ["feed_id", "user_id", "timestamp", *ITEM]
SEED = 1477
WEIGHT = 0.2


def collect(root):
    return (
        pl.scan_parquet(sorted((root / "impressions").glob("*.parquet")))
        .select(COLUMNS)
        .explode(ITEM)
        .collect()
    )


def history_keys(frame):
    return frame.filter((pl.col("item_id") > 0) & (pl.col("user_id") > 0)).select(*ITEM, "user_id").unique()


def counts(current, former):
    keys = history_keys(former)
    prior = keys.group_by(ITEM).len().rename({"len": "total"})
    return (
        current.join(prior, on=ITEM, how="left", validate="m:1")
        .join(keys.with_columns(pl.lit(True).alias("self")), on=[*ITEM, "user_id"], how="left", validate="m:1")
        .with_columns(
            pl.when(pl.col("user_id") > 0)
            .then(pl.col("total").fill_null(0).cast(pl.Int32) - pl.col("self").fill_null(False).cast(pl.Int32))
            .otherwise(0)
            .alias("available")
        )
    )


def coverage(rows):
    eligible = rows.filter(pl.col("available") > 0)
    return {
        "rows": rows.height,
        "feeds": rows["feed_id"].n_unique(),
        "covered_rows": eligible.height,
        "covered_feeds": eligible["feed_id"].n_unique(),
        "at_least_two_distinct_users": int((rows["available"] >= 2).sum()),
    }


def check_donor_folds(rows):
    columns = ["feed_id", "user_id", "timestamp"]
    actual = rows.select(columns).unique().sort("feed_id")
    folds = pl.read_parquet(OOF / "folds.parquet").sort("feed_id")
    if not folds.select(columns).equals(actual):
        raise ValueError("Donor users or timestamps differ from the OOF assignment")
    distinct = folds.group_by("user_group").agg(pl.col("fold").n_unique())
    if distinct["fold"].max() != 1 or folds["fold"].n_unique() != 3:
        raise ValueError("Donor scoring must hold out each user group in one fold")
    return {"folds": folds["fold"].n_unique(), "user_groups": distinct.height}


def teacher_bank(rows):
    rows = rows.sort(KEYS)
    keys = rows.select(KEYS)
    feed, item = (keys[key].to_numpy() for key in KEYS)
    size = rows.select(pl.len().over("feed_id")).to_series().to_numpy()
    ensemble = []
    for seed in SEEDS:
        file = OOF / f"oof_nn_seed-{seed}.parquet"
        archive = pl.read_parquet(file, columns=[*KEYS, "score"]).sort(KEYS)
        if not archive.select(KEYS).equals(keys):
            raise ValueError(f"Teacher donor keys changed in {file.name}")
        ensemble.append((ordinal(feed, item, archive["score"].to_numpy()) - 0.5) / size)
    quantile = np.mean(ensemble, axis=0)
    return (
        rows.with_columns(pl.Series("quantile", quantile))
        .filter((pl.col("item_id") > 0) & (pl.col("user_id") > 0))
        .group_by(ITEM + ["user_id"])
        .agg(pl.col("quantile").mean().alias("personal"))
    )


def with_popularity(frame):
    measure = pl.read_parquet(FULL_PRIOR, columns=["item_id", "views"])
    return frame.join(measure, on="item_id", how="left", validate="m:1").with_columns(
        (1 + pl.col("views").fill_null(0)).log(2).floor().cast(pl.Int8).alias("popularity")
    )


def comparable(rows, donors):
    catalogue = donors.group_by(ITEM).agg(
        pl.len().cast(pl.Int32).alias("total"),
        pl.col("personal").sum().alias("total_score"),
        "user_id",
    )
    bank = with_popularity(catalogue).sort(ITEM)
    scored = (
        with_popularity(rows)
        .join(catalogue.drop("user_id"), on=ITEM, how="left", validate="m:1")
        .join(donors, on=[*ITEM, "user_id"], how="left", validate="m:1")
        .with_columns(
            pl.when(pl.col("user_id") > 0)
            .then(pl.col("total").fill_null(0) - pl.col("personal").is_not_null().cast(pl.Int32))
            .otherwise(0)
            .alias("available")
        )
        .with_columns(
            pl.when(pl.col("available") > 0)
            .then((pl.col("total_score") - pl.col("personal").fill_null(0)) / pl.col("available"))
            .otherwise(None)
            .alias("norm")
        )
        .sort(KEYS)
    )
    pools = defaultdict(list)
    for item, cat, total, quality, users, popularity in bank.select(
        *ITEM, "total", "total_score", "user_id", "popularity"
    ).iter_rows():
        pools[(cat, total, popularity)].append((item, quality / total, users))

    placebo = np.full(scored.height, np.nan, dtype=np.float64)
    accepted = np.flatnonzero(scored["available"].to_numpy() > 0)
    rng = np.random.default_rng(SEED)
    selection = {}
    for index, (item, cat, user, count, popularity) in zip(
        accepted, scored[accepted].select(*ITEM, "user_id", "available", "popularity").iter_rows()
    ):
        key = (item, cat, user)
        if key not in selection:
            values = pools[(cat, count, popularity)]
            if len(values):
                start = int(rng.integers(len(values)))
                for offset in range(len(values)):
                    pair_id, pair_quality, pair_users = values[(start + offset) % len(values)]
                    if pair_id != item and user not in pair_users:
                        selection[key] = pair_quality
                        break
            selection.setdefault(key, np.nan)
        placebo[index] = selection[key]
    return scored.with_columns(pl.Series("placebo", placebo, nan_to_null=True))


def results(rows):
    feed, user, item, label, score, support, real, placebo = (
        rows[k].to_numpy()
        for k in ("feed_id", "user_id", "item_id", "target", "score", "available", "norm", "placebo")
    )
    _, starts, length = np.unique(feed, return_index=True, return_counts=True)
    if len(np.unique(np.column_stack((feed, item)), axis=0)) != len(feed):
        raise ValueError("Candidates should be unique within each evaluated slate")
    cluster = np.where(user[starts] > 0, user[starts], -(feed[starts].astype(np.int64) + 1))
    base = (score - 0.5) / np.repeat(length, length)
    valid = np.isfinite(placebo)
    shrink = support / (support + 2.0)
    metrics = {}
    ranks = {
        "r02": base,
        "real": base + np.where(valid, WEIGHT * shrink * (real - 0.5), 0),
        "placebo": base + np.where(valid, WEIGHT * shrink * (placebo - 0.5), 0),
        "oracle_matched": base + 2 * np.where(valid, 2 * label - 1, 0),
        "oracle_all_covered": base + 2 * np.where(support > 0, 2 * label - 1, 0),
    }
    for name, x in ranks.items():
        metrics[name] = per_feed_ndcg(feed, label, ordinal(feed, item, x))[1]
    return {
        **coverage(rows),
        "positive_rows": int(label.sum()),
        "matched_rows": int(valid.sum()),
        "matched_positive_rows": int(label[valid].sum()),
        "matched_feeds": int(np.unique(feed[valid]).size),
        "views_zero_share_among_matched": float((rows['popularity'].to_numpy()[valid] == 0).mean()),
        "label_free_correlation_to_recipient_r02": {
            "real": float(np.corrcoef(base[valid], real[valid])[0, 1]),
            "placebo": float(np.corrcoef(base[valid], placebo[valid])[0, 1]),
        },
        "ndcg": {name: float(metric.mean()) for name, metric in metrics.items()},
        "paired": {
            key: paired_statistics(metrics[active] - metrics[reference], cluster)
            for key, active, reference in (
                ("real_vs_r02", "real", "r02"),
                ("real_vs_placebo", "real", "placebo"),
                ("placebo_vs_r02", "placebo", "r02"),
            )
        },
        "restricted_oracle_gain": {
            name: float((metrics[name] - metrics["r02"]).mean())
            for name in ("oracle_matched", "oracle_all_covered")
        },
    }


def main():
    val = collect(VAL)
    old = val.filter(pl.col("timestamp") <= FIT_END)
    recipient = val.filter(pl.col("timestamp") > FIT_END)
    if old["timestamp"].max() >= recipient["timestamp"].min():
        raise ValueError("All donor feeds should precede every validation query")
    donor_folds = check_donor_folds(old)
    scored = comparable(recipient, teacher_bank(old))
    reference = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(KEYS)
    if not reference.select(KEYS).equals(scored.select(KEYS)):
        raise ValueError("Held-out r02 rank keys changed")
    labels = (
        pl.scan_parquet(sorted((VAL / "impressions").glob("*.parquet")))
        .filter(pl.col("timestamp") > FIT_END)
        .select(*KEYS, "target")
        .explode("item_id", "target")
        .sort(KEYS)
        .collect()
    )
    if not reference.select(*KEYS, "target").equals(labels):
        raise ValueError("Archived r02 targets changed")
    scored = scored.with_columns(reference["score"], labels["target"])
    test = collect(TEST)
    if val["timestamp"].max() >= test["timestamp"].min():
        raise ValueError("All validation inputs should precede test")
    areas = {
        "donor_max_timestamp": old["timestamp"].max(),
        "donor_feeds": old["feed_id"].n_unique(),
        "donor_oof_assignment": donor_folds,
        "weight": WEIGHT,
        "early": results(scored.filter(pl.col("timestamp") <= TUNE_END)),
        "late": results(scored.filter(pl.col("timestamp") > TUNE_END)),
        "only_metadata_test_coverage": coverage(counts(test, val)),
    }
    (HERE / "results.json").write_text(json.dumps(areas, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
