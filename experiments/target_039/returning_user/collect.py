"""Stream official production logs and keep history only for returning evaluation users."""

import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import polars as pl

RAW = Path("/tmp/avito-ml-cup-2026/neural-raw")
VAL = Path("/tmp/avito-model-plan/real_val")
OUT = Path("/tmp/avito-fulltrain/returning-user-039")
ARCHIVE = RAW.parent / "competition-index.zip"
COLUMNS = ("feed_id", "timestamp", "user_id", "item_id", "category_id", "pos", "target", "item_id__embedding_idx")


def raw_feeds(root):
    return pl.scan_parquet(sorted((root / "impressions").glob("*.parquet")))


def main():
    kaggle = Path("/kaggle/input")
    if kaggle.is_dir():
        archive_path, = kaggle.rglob("competition.zip")
        prior_map, = kaggle.rglob("prior-map.json")
        prepared = prior_map.parent
        val_root, test_root = prepared / "val", prepared / "test"
        destination = Path("/kaggle/working")
    else:
        archive_path, val_root, test_root, destination = ARCHIVE, VAL, RAW / "test", OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=archive_path)
    parser.add_argument("--val", type=Path, default=val_root)
    parser.add_argument("--test", type=Path, default=test_root)
    parser.add_argument("--out", type=Path, default=destination)
    args = parser.parse_args()
    evaluation = pl.concat(
        [raw_feeds(root).select("user_id", "timestamp") for root in (args.val, args.test)]
    ).collect()
    users = evaluation["user_id"].filter(evaluation["user_id"] > 0).unique().implode()
    earliest = evaluation["timestamp"].min()
    chunks = []
    seen = 0
    with ZipFile(args.archive) as archive:
        parts = sorted(
            name for name in archive.namelist()
            if "/train/impressions/" in name and name.endswith(".parquet")
        )
        if len(parts) != 512:
            raise ValueError("Expected 512 official production shards")
        for index, filename in enumerate(parts, start=1):
            file = BytesIO(archive.read(filename))
            source = pl.read_parquet(file, columns=COLUMNS)
            if source["timestamp"].max() >= earliest:
                raise ValueError("Production must precede evaluation")
            seen += len(source)
            chunks.append(source.filter(pl.col("user_id").is_in(users)))
            if index % 64 == 0:
                print(f"Scanned {index} shards and {seen:,} feeds", flush=True)
    if seen != 3151208:
        raise ValueError("Wrong full-train coverage")
    frame = pl.concat(chunks).sort("user_id", "timestamp", "feed_id")
    args.out.mkdir(parents=True, exist_ok=True)
    partial = args.out / "prior-feeds.partial.parquet"
    frame.write_parquet(partial)
    partial.replace(args.out / "prior-feeds.parquet")
    print(f"Retained {len(frame):,} past feeds for {frame['user_id'].n_unique():,} known evaluation users", flush=True)


if __name__ == "__main__":
    main()
