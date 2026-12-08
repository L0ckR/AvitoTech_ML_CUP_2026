"""Count distinct item-vector indices in the original production split."""
import argparse
import json
from pathlib import Path

import polars as pl

INDEX = "item_id__embedding_idx"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    paths = [v["path"] for v in manifest.values()]
    if len(paths) != 62 or len({Path(x).resolve() for x in paths}) != 62:
        raise ValueError("Expected 62 verified production shards")
    frequencies = (
        pl.scan_parquet(paths).select("item_id", INDEX).explode("item_id", INDEX)
        .filter((pl.col("item_id") > 0) & (pl.col(INDEX) >= 0))
        .group_by("item_id").agg(pl.col(INDEX).n_unique().alias("indices"))
        .select(pl.len().alias("ids_with_vector"),
                (pl.col("indices") >= 2).sum().alias("ids_with_multiple_indices")).collect().row(0, named=True)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"parts": len(paths), **frequencies}, indent=2) + "\n")


if __name__ == "__main__":
    main()
