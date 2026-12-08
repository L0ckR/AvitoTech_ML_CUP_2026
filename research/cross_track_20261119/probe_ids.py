"""Contrast true candidate ID agreement with numerically shifted IDs."""

import argparse
import json
from pathlib import Path

import polars as pl


def split(path):
    files = sorted(path.glob("*.parquet"))
    if not files:
        raise ValueError(f"No impression parquet files in {path}")
    grouped = (pl.scan_parquet(files).select("item_id", "category_id")
               .explode("item_id", "category_id").filter(pl.col("item_id") > 0)
               .group_by("item_id").agg(pl.col("category_id").first(),
                                         pl.col("category_id").n_unique().alias("categories"))
               .collect(engine="streaming"))
    single = grouped.filter(pl.col("categories") == 1).drop("categories")
    return single, {"shards": len(files), "distinct_ids": len(grouped), "min_id": grouped["item_id"].min(),
                    "max_id": grouped["item_id"].max(), "one_category_count": len(single)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--raw", type=Path, default=Path("/tmp/avito-ml-cup-2026/neural-raw"))
    parser.add_argument("--val", type=Path, default=Path("/tmp/avito-model-plan/real_val/impressions"))
    args = parser.parse_args()
    val, val_info = split(args.val)
    test, test_info = split(args.raw / "test/impressions")
    _, train_info = split(args.raw / "train/impressions")
    matches = {}
    for shift in (0, 1, 1_234_567):
        joined = val.join(test.with_columns(pl.col("item_id") + shift), on="item_id", how="inner", validate="1:1")
        agreement = joined.select((pl.col("category_id") == pl.col("category_id_right")).mean()).item()
        matches[str(shift)] = {"numeric_matches": len(joined), "category_agreement": agreement}
    result = {"val": val_info, "test": test_info, "train16": train_info, "val_test_match": matches}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
