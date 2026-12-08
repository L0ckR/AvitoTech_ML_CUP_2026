"""Build a timestamp-truncated catalogue of observations by independent buyers."""

import argparse
import json
from pathlib import Path

import polars as pl

from ..market.graph import RAW_VAL, ROSTER

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-market-entry")
PRODUCTION = Path("/tmp/avito-catalog-demand/chronological_complete.parquet")
SOURCE_END = 1789603200  # 17 September at 00:00 UTC.
OFFICIAL_END = 1789851600  # 19 September at 21:00 UTC.
DAY = 86400
DAYS = 10
SEED = 73631
MODULUS = 4
KEYS = ["item_id", "category_id"]
INDEX = "item_id__embedding_idx"


def cutoffs():
    p = pl.scan_parquet(PRODUCTION).select("timestamp", "user_id").unique().collect()
    v = pl.scan_parquet(str(RAW_VAL / "impressions/*.parquet")).select("timestamp", "user_id").unique().collect()
    assert p["timestamp"].min() >= SOURCE_END and v["timestamp"].min() >= OFFICIAL_END
    buyers = pl.concat([p["user_id"], v["user_id"]]).unique()
    buyers = buyers.filter(buyers > 0)
    return buyers, p["timestamp"].min(), v["timestamp"].min()


def build(work):
    buyers, production_first, official_first = cutoffs()
    work.mkdir(parents=True, exist_ok=True)
    stage = work / "parts-per-window"
    stage.mkdir(exist_ok=True)
    paths = sorted(json.loads(ROSTER.read_text()).values())
    assert len(paths) == 128 and len(set(paths)) == 128
    cols = [*KEYS, INDEX]
    common = pl.col("timestamp") >= SOURCE_END - DAYS * DAY
    cuts = [SOURCE_END, OFFICIAL_END]
    inventory = {"source_shards": len(paths), "exclusion_buyers": len(buyers),
                 "bank_item_hash_modulus": MODULUS, "window_days": DAYS,
                 "first_production_query": production_first, "first_official_query": official_first,
                 "streams": {}}
    for i, path in enumerate(paths):
        part = stage / f"{i:03}.parquet"
        if part.exists():
            continue
        raw = (pl.scan_parquet(path)
               .filter(common & (pl.col("timestamp") < OFFICIAL_END) & (pl.col("user_id") > 0)
                       & ~pl.col("user_id").is_in(buyers.implode()))
               .select("timestamp", *cols).explode(cols)
               .filter((pl.col("item_id") > 0) & (pl.col("category_id") >= 0)
                       & (pl.col(INDEX) >= 0)
                       & (pl.col("item_id").hash(seed=SEED) % MODULUS == 0)))
        aux = []
        for j, end in enumerate(cuts):
            day = (end - 1 - pl.col("timestamp")) // DAY
            time_ok = day.is_between(0, DAYS-1)
            mask = pl.when(time_ok).then(pl.lit(2, dtype=pl.UInt32).pow(day.clip(0, DAYS))).otherwise(0)
            aux += [mask.cast(pl.UInt16).alias(f"mask{j}"), time_ok.alias(f"seen{j}")]
        hits = (raw.with_columns(aux).group_by(KEYS)
                .agg(*[pl.col(INDEX).filter(pl.col(f"seen{j}")).min().alias(f"ix_min{j}") for j in range(2)],
                     *[pl.col(INDEX).filter(pl.col(f"seen{j}")).max().alias(f"ix_max{j}") for j in range(2)],
                     *[pl.col(f"mask{j}").bitwise_or() for j in range(2)],
                     *[pl.col(f"seen{j}").sum().alias(f"n{j}") for j in range(2)]).collect())
        tmp = part.with_suffix(".partial")
        hits.write_parquet(tmp)
        tmp.replace(part)
        if (i + 1) % 32 == 0:
            print("Processed source shards", i + 1, flush=True)
    reduced = (pl.scan_parquet([stage / f"{i:03}.parquet" for i in range(len(paths))]).group_by(KEYS)
               .agg(*[pl.col(f"ix_min{j}").min() for j in range(2)],
                    *[pl.col(f"ix_max{j}").max() for j in range(2)],
                    *[pl.col(f"mask{j}").bitwise_or() for j in range(2)],
                    *[pl.col(f"n{j}").sum() for j in range(2)])
               .collect())
    for j, end in enumerate(cuts):
        conflict = reduced[f"ix_min{j}"] != reduced[f"ix_max{j}"]
        stable = reduced.filter(~conflict)
        current = (stable.filter(pl.col(f"n{j}") > 0)
                   .select(*KEYS, pl.col(f"ix_min{j}").alias(INDEX),
                           pl.col(f"mask{j}").alias("mask"), pl.col(f"n{j}").alias("n"))
                   .sort(INDEX, *KEYS))
        assert current["mask"].min() > 0 and current["mask"].max() < 2 ** DAYS
        inventory["streams"][str(j)] = {"possible_timestamp_min": end - DAYS * DAY,
                                         "timestamp_strictly_before": end, "distinct_item_category": len(current),
                                         "inconsistent_item_category_embedding_rows": int(conflict.sum()),
                                         "observed_candidate_rows": current["n"].sum()}
        current.write_parquet(work / f"bank{j}.parquet")
    (work / "source.json").write_text(json.dumps(inventory, indent=2) + "\n")
    print(inventory, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    build(args.work)
