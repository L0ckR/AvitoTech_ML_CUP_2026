"""Infer the typical retrieval-channel profile of each historical item from past impressions."""

from pathlib import Path
import json

import polars as pl

WORK = Path("/tmp/avito-historical-retrieval-affinity")
VAL = Path("/tmp/avito-model-plan/real_val/impressions")
RAW = Path("/tmp/avito-expand120-20261120/raw-inventory.json")
CHANNELS = ["f1", "f2", "f3"]
HERE = Path(__file__).resolve().parent


def main():
    WORK.mkdir(exist_ok=True)
    val = pl.scan_parquet(sorted(VAL.glob("*.parquet")))
    vu = val.select("user_id").unique().collect()["user_id"].drop_nulls()
    vu = vu.filter(vu > 0)
    first = val.select(pl.col("timestamp").min()).collect().item()
    ids = (
        pl.concat(
            [
                val.select(pl.col(key).explode().alias("item_id"))
                for key in ["item_id", "history__item_id"]
            ]
        )
        .filter(pl.col("item_id") > 0)
        .unique()
        .collect()["item_id"]
    )
    names = list(json.loads(RAW.read_text()).values())
    parts = []
    for i in range(0, len(names), 8):
        rows = (
            pl.scan_parquet(names[i : i + 8])
            .filter(
                (pl.col("timestamp") < first) & ~pl.col("user_id").is_in(vu.implode())
            )
            .select("item_id", *CHANNELS)
            .explode("item_id", *CHANNELS)
            .filter(pl.col("item_id").is_in(ids.implode()))
            .filter(pl.all_horizontal(pl.col(CHANNELS).is_finite().fill_null(False)))
            .group_by("item_id")
            .agg(pl.len().alias("n"), pl.col(CHANNELS).cast(pl.Float64).sum())
            .collect()
        )
        parts.append(rows)
    all_items = (
        pl.concat(parts)
        .group_by("item_id")
        .agg(pl.col("n", *CHANNELS).sum())
        .with_columns((pl.col(CHANNELS) / pl.col("n")).cast(pl.Float32))
        .sort("item_id")
    )
    all_items.write_parquet(WORK / "profiles.parquet")
    print(
        {
            "shards": len(names),
            "profiles": len(all_items),
            "observations": int(all_items["n"].sum()),
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
