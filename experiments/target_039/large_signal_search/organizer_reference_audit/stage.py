"""Present original production shards to both unmodified reference CLIs with an untouched test of validation waves."""

import hashlib
import json
from pathlib import Path
import zipfile
import polars as pl

from ..shared_assortment.stage import FILES
from ..market.graph import RAW_VAL, RAW_TRAIN

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-reference-audit")
GOLD = Path("/tmp/avito-ml-cup-2026/baseline")
OLD = Path("/tmp/avito-ml-cup-2026/main-train-r01")
FOLD = 1790110848


def main():
    WORK.mkdir(exist_ok=True)
    zip_path = Path("/tmp/avito-current-official-baseline.zip")
    fromzip = {}
    with zipfile.ZipFile(zip_path) as z:
        for part in z.namelist():
            if "/" in part:
                continue
            b = z.read(part)
            assert b == (GOLD / part).read_bytes()
            fromzip[part] = hashlib.sha256(b).hexdigest()
    old = json.loads((OLD / "run.json").read_text())
    raw = {Path(f).name: Path(f) for f in FILES}
    selected = [raw[n] for n in old["train_files"]]
    root = WORK / "data"
    for split, source in [
        ("train", RAW_TRAIN / "item_embeddings"),
        ("val", RAW_VAL),
        ("test", RAW_VAL),
    ]:
        folder = root / split
        folder.mkdir(parents=True, exist_ok=True)
        link = folder / "item_embeddings"
        if not link.exists():
            link.symlink_to(source, target_is_directory=True)
    tr = root / "train" / "impressions"
    tr.mkdir(exist_ok=True)
    for p in selected:
        if not (tr / p.name).exists():
            (tr / p.name).symlink_to(p)
    assert len(list(tr.glob("*.parquet"))) == 16
    va = root / "val" / "impressions"
    va.mkdir(exist_ok=True)
    stats = dict(
        shards=16,
        source_feeds=0,
        source_candidates=0,
        selection_feeds=0,
        selection_candidates=0,
    )
    for p in selected:
        vv = (
            pl.read_parquet(p, columns=["feed_id", "item_id"])
            .select(pl.len(), pl.col("item_id").list.len().sum())
            .row(0)
        )
        stats["source_feeds"] += vv[0]
        stats["source_candidates"] += vv[1]
    for p in sorted((RAW_VAL / "impressions").glob("*.parquet")):
        small = pl.read_parquet(p).filter(pl.col("timestamp") <= FOLD)
        if len(small):
            stats["selection_feeds"] += len(small)
            stats["selection_candidates"] += int(small["item_id"].list.len().sum())
            small.write_parquet(va / p.name)
    te = root / "test" / "impressions"
    if not te.exists():
        te.symlink_to(RAW_VAL / "impressions", target_is_directory=True)
    assert (
        stats["source_candidates"] == old["models"]["baseline"]["train_rows"]
        and stats["selection_feeds"] == 7543
    )
    stats.update(
        archive_sha256=hashlib.sha256(zip_path.read_bytes()).hexdigest(),
        files_sha256=fromzip,
        train_shard_names=old["train_files"],
        calibration_last_timestamp=FOLD,
        validation_contains_scored_waves=False,
    )
    (HERE / "inputs.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    main()
