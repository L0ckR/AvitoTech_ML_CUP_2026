"""Verify which raw identifiers can be reused across the three split-specific lookup tables."""

import json
import numpy as np
import polars as pl
from .stage import HERE, FILES, RAW_TRAIN, RAW_VAL
from ..market.graph import embeddings
from ..shared_assortment.stage import VFILES
from pathlib import Path

TEST = Path("/tmp/avito-ml-cup-2026/neural-raw/test")


def main():
    sources = {
        "train": FILES,
        "val": VFILES,
        "test": list((TEST / "impressions").glob("*.parquet")),
    }
    fs = {
        name: pl.scan_parquet(paths).select("feed_id").collect()["feed_id"].to_numpy()
        for name, paths in sources.items()
    }
    ranks = {
        k: dict(
            count=len(ids),
            min=int(ids.min()),
            max=int(ids.max()),
            unique=int(len(np.unique(ids))),
        )
        for k, ids in fs.items()
    }
    overlap = {
        a + "_" + b: int(np.intersect1d(fs[a], fs[b]).size)
        for a, b in [("train", "val"), ("val", "test"), ("train", "test")]
    }
    raw = {"train": RAW_TRAIN, "val": RAW_VAL, "test": TEST}
    choices = {}
    for split in ["val", "test"]:
        df = (
            pl.scan_parquet(sources[split])
            .select("item_id", "item_id__embedding_idx")
            .explode("item_id", "item_id__embedding_idx")
            .filter((pl.col("item_id") > 0) & (pl.col("item_id__embedding_idx") >= 0))
            .collect()
        )
        choices[split] = df.unique("item_id", keep="first")
    shared = (
        choices["val"]
        .join(choices["test"], on="item_id", suffix="_test")
        .sort(pl.col("item_id").hash(seed=667))
        .head(10000)
    )
    indices = [
        shared[k].to_numpy()
        for k in ["item_id__embedding_idx", "item_id__embedding_idx_test"]
    ]
    v = embeddings(RAW_VAL)
    t = embeddings(TEST)
    corr = dict(
        common_ids=len(shared),
        same_idx=int((indices[0] == indices[1]).sum()),
        exact_same_vectors=int(np.all(v[indices[0]] == t[indices[1]], axis=1).sum()),
    )
    specs = {
        k: dict(shape=list(embeddings(v).shape), dtype=str(embeddings(v).dtype))
        for k, v in raw.items()
    }
    out = dict(
        feed_ids=ranks, overlap=overlap, val_test_same_item=corr, embedding_tables=specs
    )
    (HERE / "id-audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
