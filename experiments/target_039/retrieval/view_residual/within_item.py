"""Measure changing numeric signals when the identical item is shown to two users."""

import json
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
VAL = Path("/tmp/avito-model-plan/real_val/impressions")
R02 = Path("/tmp/avito-fulltrain/results/train-r02/ensemble-validation.parquet")
FEATURES = [f"f{i}" for i in range(1, 6)]
FIT_END = 1790110848
TUNE_END = 1790233728


def accuracy(differences):
    return float(((differences > 0) + 0.5 * (differences == 0)).mean())


def run():
    all_rows = (
        pl.scan_parquet(sorted(VAL.glob("*.parquet")))
        .select("feed_id", "item_id", "target", "user_id", "timestamp", *FEATURES)
        .explode("item_id", "target", *FEATURES)
        .filter(pl.col("item_id") > 0)
        .collect()
    )
    repeated = (
        all_rows.group_by("item_id")
        .agg(pl.len().alias("reports"), *(pl.col(f).max() - pl.col(f).min() for f in FEATURES))
        .filter(pl.col("reports") >= 2)
    )
    fit = all_rows.filter(pl.col("timestamp") <= FIT_END)
    pos = fit.filter(pl.col("target") == 1).select(FEATURES).mean().to_numpy()[0]
    neg = fit.filter(pl.col("target") == 0).select(FEATURES).mean().to_numpy()[0]
    direction = np.sign(pos - neg)
    ranks = (
        pl.read_parquet(R02, columns=["feed_id", "item_id", "score"])
        .with_columns(
            (pl.col("score") / pl.len().over("feed_id")).alias("r02_quantile")
        )
        .drop("score")
    )
    outcomes = {}
    for name, in_slice in (
        ("early", pl.col("timestamp").is_between(FIT_END + 1, TUNE_END)),
        ("late", pl.col("timestamp") > TUNE_END),
    ):
        frame = all_rows.filter(in_slice & (pl.col("user_id") > 0)).join(
            ranks, on=["feed_id", "item_id"], how="inner", validate="1:1"
        )
        matched = (
            frame.filter(pl.col("target") == 1)
            .join(frame.filter(pl.col("target") == 0), on="item_id", suffix="_neg")
            .filter(pl.col("user_id") != pl.col("user_id_neg"))
            .with_columns(
                (pl.col("timestamp") - pl.col("timestamp_neg")).abs().alias("time_gap")
            )
            .sort("time_gap", "feed_id_neg")
            .unique(subset=["feed_id", "item_id"], keep="first")
        )
        values = matched.select(FEATURES).to_numpy()
        controls = matched.select([f"{key}_neg" for key in FEATURES]).to_numpy()
        oriented = (values - controls) * direction
        r02 = (matched["r02_quantile"] - matched["r02_quantile_neg"]).to_numpy()
        outcomes[name] = {
            "pairs": len(matched),
            "unique_items": matched["item_id"].n_unique(),
            "oriented_numeric_accuracy": {
                key: accuracy(v) for key, v in zip(FEATURES, oriented.T)
            },
            "r02_percentile_accuracy": accuracy(r02),
            "median_absolute_timestamp_gap": int(matched["time_gap"].median()),
        }
    return {
        "repeated_item_ids": len(repeated),
        "within_item_range_medians": repeated.select(FEATURES).median().to_dicts()[0],
        "direction_from_rct_fit": direction.tolist(),
        "cuts": outcomes,
    }


if __name__ == "__main__":
    report = run()
    (HERE / "within-item-diagnostic.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
