"""Load and align the causal f4 snapshots used by both rankers."""

from pathlib import Path

import numpy as np
import polars as pl

VAL = Path("/tmp/avito-model-plan/real_val")
MANIFEST = Path("/tmp/avito-hindsight-expanded-039/inventory.json")
CLOCK = Path("experiments/target_039/temporal_f4/clock.json")
HIST = ("history__item_id", "history__category_id")


def old_item_values(meta, parts):
    _, candidate_id = meta
    history_ids = pl.read_parquet(sorted((VAL / "impressions").glob("*.parquet")), columns=[HIST[0]])
    pool = pl.concat([pl.Series("id", candidate_id).cast(pl.Int32),
                      history_ids.select(pl.col(HIST[0]).list.head(128)).explode(HIST[0]).to_series().rename("id")])
    pool = pool.filter(pool > 0).unique().implode()
    r_meta = pl.scan_parquet(sorted((VAL / "impressions").glob("*.parquet")))
    earliest = r_meta.select(pl.col("timestamp").min()).collect().item()
    excluded = r_meta.filter(pl.col("user_id") > 0).select(pl.col("user_id").unique()).collect()["user_id"].implode()

    def last(row):
        return row.group_by("item_id").agg(
            pl.col("f4").sort_by(["timestamp", "f4"]).last(), pl.col("timestamp").max(),
        )

    records = []
    for path in parts:
        source = pl.scan_parquet(path)
        if source.select(pl.col("timestamp").max()).collect().item() >= earliest:
            raise ValueError("Noncausal production source")
        rows = (source.filter(~pl.col("user_id").is_in(excluded)).select("timestamp", "item_id", "f4")
                .explode("item_id", "f4").filter(pl.col("item_id").is_in(pool) & pl.col("f4").is_finite()))
        records.append(last(rows).collect())
    return last(pl.concat(records)).sort("item_id")


def former_values(table, items):
    ids = table["item_id"].to_numpy()
    index = np.minimum(np.searchsorted(ids, items), len(ids) - 1)
    have = (items > 0) & (ids[index] == items)
    return (np.where(have, table["f4"].to_numpy()[index], 0.),
            np.where(have, table["timestamp"].to_numpy()[index], 0), have)
