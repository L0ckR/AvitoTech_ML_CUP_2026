"""Exact item production response contrasts from the bounded verified training cache."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

WINDOW = 43200
CUT = 1789344000  # 2026-09-14 00:00 UTC
INDEX = "item_id__embedding_idx"
ITEMS = ["item_id", INDEX, "category_id", "pos", "target", "f1", "f2", "f3"]
KEYS = ["item_id", "category_id", "position_bin", "terminal", "phase", "day", "fcell"]


def rows(path):
    frame = pl.read_parquet(path, columns=["feed_id", "user_id", "timestamp", "user_embedding", *ITEMS])
    light = (frame.filter(pl.col("user_id") > 0)
             .with_columns(pl.col("pos").list.max().alias("last"),
                           pl.col("pos").list.len().alias("length"))
             .drop("user_embedding").explode(ITEMS)
             .with_columns(pl.when(pl.col("target") > 0).then(pl.col("pos")).otherwise(-1)
                           .max().over("feed_id").alias("last_positive"))
             .filter((pl.col("item_id") > 0) & (pl.col(INDEX) >= 0)
                     & (pl.col("pos") <= pl.col("last_positive"))))
    light = light.with_columns(pl.col("target").max().over("feed_id", "item_id").alias("item_target"))
    light = light.filter(pl.col("target") == pl.col("item_target"))
    pos = pl.col("pos")
    last = pl.col("last")
    edge = pl.when(last < 30).then(last - 2).otherwise(last)
    light = light.with_columns(
        sum((pos >= q).cast(pl.Int8) for q in (1, 4, 10, 24, 60, 120)).alias("position_bin"),
        (pos == edge).alias("terminal"),
        (pl.col("timestamp") >= CUT).alias("phase"),
        (pl.col("timestamp") // 86400).cast(pl.Int16).alias("day"),
        sum((pl.col(f"f{k}").fill_nan(0.5) * 3).floor().clip(0, 2).cast(pl.Int8) * 3**(k-1)
            for k in range(1, 4)).cast(pl.Int8).alias("fcell"),
    )
    return light.drop("last_positive", "item_target", "last"), frame.select("feed_id", "user_embedding")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Archive-verified local production inventory")
    parser.add_argument("--output", type=Path, required=True, help="Destination for the local pair parquet")
    args = parser.parse_args()
    records = json.loads(args.manifest.read_text())
    paths = [Path(records[name]["path"]) for name in sorted(records)]
    if len(paths) != 62 or len({path.resolve() for path in paths}) != 62:
        raise ValueError("Expected 62 distinct cached, archive-verified production shards")
    pos, neg, profiles = [], [], []
    for i, path in enumerate(paths, 1):
        frame, people = rows(path)
        profiles.append(people)
        pos.append(frame.filter(pl.col("target") > 0))
        neg.append(frame.filter(pl.col("target") == 0))
        if i % 16 == 0:
            print("Loaded parts", i, flush=True)
    pos, neg, profiles = pl.concat(pos), pl.concat(neg), pl.concat(profiles)
    neg = neg.join(pos.select(KEYS).unique(), on=KEYS, how="semi")
    print(json.dumps({"positive_rows": pos.height, "matched_stratum_negatives": neg.height}), flush=True)
    before_join = pos.height
    neg = neg.rename({k: f"{k}_neg" for k in
                      ("feed_id", "user_id", "timestamp", INDEX, "pos", "length", "f1", "f2", "f3")})
    info = (pos.sort("timestamp", "feed_id").join_asof(
                neg.sort("timestamp_neg", "feed_id_neg"),
                left_on="timestamp", right_on="timestamp_neg", by=KEYS,
                strategy="nearest", tolerance=WINDOW, check_sortedness=False)
            .filter(pl.col("user_id_neg").is_not_null() & (pl.col("user_id") != pl.col("user_id_neg"))
                    & (pl.col("feed_id") != pl.col("feed_id_neg")))
            .with_columns((pl.col("timestamp") - pl.col("timestamp_neg")).abs().alias("delta_second"),
                          sum((pl.col(f"f{k}") - pl.col(f"f{k}_neg")).abs()
                              for k in range(1,4)).alias("field_gap"))
            .sort("delta_second", "field_gap", "feed_id", "feed_id_neg")
            .unique(["item_id", "category_id", "phase"], keep="first", maintain_order=True))
    print(json.dumps({"positive_rows": before_join, "matched_pairs": info.height,
                      "fit_pairs": info.filter(~pl.col("phase")).height,
                      "held_pairs": info.filter(pl.col("phase")).height}), flush=True)
    info = (info.join(profiles, on="feed_id", how="left", validate="m:1")
            .join(profiles.rename({"feed_id": "feed_id_neg", "user_embedding": "user_embedding_neg"}),
                  on="feed_id_neg", how="left", validate="m:1"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    info.write_parquet(args.output)
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
