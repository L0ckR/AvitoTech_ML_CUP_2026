"""Build item statistics from labeled production impressions preceding validation."""

import argparse
from pathlib import Path

import polars as pl

PRIOR_FEATURES = ("item_log_views", "item_engagement")
HISTORY_FEATURE = "item_log_history_users"
PRIOR_DEFAULTS = dict(zip((*PRIOR_FEATURES, HISTORY_FEATURE), (0, 1, 0)))


def item_priors(production: pl.LazyFrame) -> pl.DataFrame:
    """Use production position to estimate expected engagement per impression."""
    positions = production.group_by("pos").agg(
        ((pl.col("target").sum() + 0.4) / (pl.len() + 20)).alias("expected")
    ).collect(engine="streaming")
    return (
        production.select("item_id", "pos", "target")
        .filter(pl.col("item_id") > 0)
        .join(positions.lazy(), on="pos", nulls_equal=True)
        .group_by("item_id")
        .agg(
            pl.len().cast(pl.Float32).log1p().alias("item_log_views"),
            ((pl.col("target").sum() + 1) / (pl.col("expected").sum() + 1))
            .cast(pl.Float32).alias("item_engagement"),
        )
        .collect(engine="streaming")
    )


def add_item_priors(frame: pl.DataFrame, priors: pl.DataFrame) -> pl.DataFrame:
    """Keep candidate order and give unseen items zero views and neutral engagement."""
    return frame.join(priors, on="item_id", how="left", validate="m:1", maintain_order="left").with_columns(
        pl.col(name).fill_null(value) for name, value in PRIOR_DEFAULTS.items() if name in priors.columns
    )


def priors_from_impressions(impressions: pl.LazyFrame) -> pl.DataFrame:
    """Add the distinct historical audience of each item to its impression priors."""
    views = item_priors(impressions.select("item_id", "pos", "target").explode("item_id", "pos", "target"))
    history = (
        impressions.select("user_id", pl.col("history__item_id").alias("item_id"))
        .explode("item_id").filter(pl.col("item_id") > 0).group_by("item_id")
        .agg(pl.col("user_id").n_unique().cast(pl.Float32).log1p().alias(HISTORY_FEATURE))
        .collect(engine="streaming")
    )
    return views.join(history, on="item_id", how="full", coalesce=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("impressions", nargs="+", type=Path, help="Raw train impressions Parquet shards")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    priors_from_impressions(pl.scan_parquet(args.impressions)).write_parquet(args.output, compression="zstd")
