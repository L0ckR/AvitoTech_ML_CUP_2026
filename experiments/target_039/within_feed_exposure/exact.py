"""Count within-feed repeated official train item IDs and mixed response labels."""

import argparse
import json
from pathlib import Path

import polars as pl

LISTS = ["item_id", "pos", "target", "category_id", "item_id__embedding_idx", "f1", "f2", "f3", "f4", "f5"]


def load_duplicate_paths(part):
    result = {}
    for name in sorted(part):
        path = part[name]["path"]
        base = pl.scan_parquet(path).select("feed_id", "timestamp", "user_id", "item_id", "target")
        stats = base.select(pl.len().alias("feeds"), pl.col("item_id").list.len().sum().alias("candidates"),
                            pl.col("target").list.sum().sum().alias("positives"),
                            (pl.col("item_id").list.n_unique() < pl.col("item_id").list.len()).sum().alias("duplicate_feeds")).collect().row(0, named=True)
        if stats["duplicate_feeds"]:
            print(name, stats["duplicate_feeds"], flush=True)
            selected = (pl.scan_parquet(path).select("feed_id", "timestamp", "user_id", *LISTS)
                       .filter(pl.col("item_id").list.n_unique() < pl.col("item_id").list.len())
                       .with_columns(pl.col("pos").list.max().alias("last_pos"))
                       .explode(LISTS).filter(pl.col("item_id") > 0).collect())
            groups = (selected.sort("pos").group_by("feed_id", "item_id").agg(
                pl.len().alias("rows"),
                pl.col("pos").n_unique().alias("positions"),
                pl.col("pos").min().alias("early_pos"),
                pl.col("pos").max().alias("late_pos"),
                pl.col("target").sum().alias("positives"),
                pl.col("target").first().alias("early_target"),
                pl.col("target").last().alias("late_target"),
                pl.col("last_pos").first(),
                pl.col("item_id__embedding_idx").n_unique().alias("vectors"),
                pl.struct("f1", "f2", "f3", "f4", "f5").n_unique().alias("f_encodings"),
            ).filter(pl.col("rows") > 1))
            mixed = groups.filter((pl.col("positives") > 0) & (pl.col("positives") < pl.col("rows")))
            informative = mixed.filter((pl.col("rows") == 2) & (pl.col("positions") == 2))
            stats.update({"groups": groups.height, "mixed": mixed.height, "informative": informative.height,
                          "positive_first": int(informative["early_target"].sum()),
                          "positive_second": int(informative["late_target"].sum()),
                          "shared_vector": int((informative["vectors"] == 1).sum()),
                          "shared_f_encoding": int((informative["f_encodings"] == 1).sum())})
        result[name] = stats
    overall = {
        key: sum(item.get(key, 0) for item in result.values())
        for key in sorted(set().union(*(item.keys() for item in result.values())))
    }
    return {"overall": overall, "shards": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Local CRC-verified train inventory")
    parser.add_argument("--output", type=Path, required=True, help="Destination audit JSON file")
    args = parser.parse_args()
    parts = json.loads(args.manifest.read_text())
    if len(parts) != 62 or len({Path(part["path"]).resolve() for part in parts.values()}) != 62:
        raise ValueError("Expected the original 62 distinct archive-verified production shards")
    report = load_duplicate_paths(parts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["overall"], flush=True)


if __name__ == "__main__":
    main()
