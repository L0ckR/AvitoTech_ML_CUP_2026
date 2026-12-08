"""Recover historical production order of exact shared listings and the query-time numeric features."""

import json
from pathlib import Path
import numpy as np
import polars as pl
from ..shared_assortment.stage import WORK as SHARED, FILES, VFILES
from ..conditional_audience.data import WORK as USERS

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-repeated-slate-order")
FS = ["f1", "f2", "f3", "f4", "f5"]
DATA = ["item_id", "category_id", "pos", *FS]
FEATURE = ["category_id", "len", "share", *FS, *["mean_" + x for x in FS]]


def flatten(raw):
    f = (
        raw.select("feed_id", "doc", "timestamp", *DATA)
        .with_columns(
            pl.col("item_id").list.len().alias("len"),
            pl.col("pos").list.max().alias("end"),
            *[pl.col(x).list.mean().alias("mean_" + x) for x in FS],
        )
        .explode(DATA)
    )
    return f.with_columns(
        (1 - pl.col("pos") / pl.max_horizontal("end", pl.lit(1)))
        .cast(pl.Float32)
        .alias("priority"),
        (pl.len().over("doc", "category_id") / pl.col("len"))
        .cast(pl.Float32)
        .alias("share"),
    )


def main():
    WORK.mkdir(exist_ok=True)
    allowed = pl.read_parquet(USERS / "roster.parquet", columns=["user_id"])
    don = pl.read_parquet(SHARED / "donors.parquet").join(
        allowed, on="user_id", how="semi"
    )
    held = (
        pl.read_parquet(SHARED / "held.parquet")
        .join(allowed, on="user_id", how="semi")
        .sort("feed_id")
        .with_row_index("doc")
        .with_columns(pl.col("doc").cast(pl.Int32))
    )
    assert (
        not np.intersect1d(don["user_id"], held["user_id"]).size
        and don["timestamp"].max() < held["timestamp"].min()
    )
    valid = (
        pl.read_parquet(
            VFILES, columns=["feed_id", "timestamp", "item_id", "category_id", *FS]
        )
        .sort("feed_id")
        .with_row_index("doc", offset=len(held))
        .with_columns(pl.col("doc").cast(pl.Int32))
    )
    assert held["timestamp"].max() < valid["timestamp"].min()
    # Empty placeholder for the unavailable original position; excluded from every model input.
    valid = valid.with_columns(
        pl.col("item_id").list.eval(pl.element() * 0).alias("pos")
    )
    v = (
        flatten(valid)
        .with_columns(pl.lit("val").alias("split"))
        .select("doc", "feed_id", "timestamp", "item_id", "priority", *FEATURE, "split")
    )
    term = np.load(SHARED / "terms.npy")
    lookup = np.full(max(term) + 1, -1, "i4")
    lookup[term] = np.arange(len(term), dtype="i4")
    do = don.select("feed_id", pl.col("doc").cast(pl.Int32))
    ho = held.select("feed_id", "doc")
    packs = WORK / "parts"
    packs.mkdir(exist_ok=True)
    total = 0
    qs = []
    for j, path in enumerate(FILES):
        raw = pl.read_parquet(path, columns=["feed_id", "timestamp", *DATA])
        dd = raw.join(do, on="feed_id", how="inner")
        data = flatten(dd)
        ids = data["item_id"].to_numpy()
        known = (ids > 0) & (ids < len(lookup))
        loc = np.full(len(ids), -1, "i4")
        loc[known] = lookup[ids[known]]
        data = data.with_columns(pl.Series("term", loc))
        keep = (
            data.filter(pl.col("term") >= 0)
            .sort("pos")
            .unique(["doc", "term"], keep="first")
        )
        keep.select("doc", "timestamp", "term", "priority", *FEATURE).write_parquet(
            packs / f"{j:03}.parquet"
        )
        total += len(keep)
        hh = raw.join(ho, on="feed_id", how="inner")
        if len(hh):
            qs.append(
                flatten(hh)
                .with_columns(pl.lit("held").alias("split"))
                .select(v.columns)
            )
        if j % 128 == 127:
            print("scanned", j + 1, "postings", total, flush=True)
    heldq = pl.concat(qs)
    # Remove all repeated/anonymous IDs from the production hold where ordering is ambiguous.
    bad = (
        heldq.group_by("doc")
        .agg(
            (pl.col("item_id").n_unique() != pl.len()).alias("dups"),
            (pl.col("item_id") <= 0).any().alias("zero"),
        )
        .filter(pl.col("dups") | pl.col("zero"))["doc"]
    )
    heldq = heldq.filter(~pl.col("doc").is_in(bad.implode()))
    q = pl.concat([heldq, v], how="vertical_relaxed").sort("doc", "item_id")
    ii = q["item_id"].to_numpy()
    loc = np.full(len(ii), -1, "i4")
    ok = (ii > 0) & (ii < len(lookup))
    loc[ok] = lookup[ii[ok]]
    q = q.with_columns(pl.Series("term", loc)).with_columns(
        pl.col("doc").rle_id().cast(pl.Int32).alias("q")
    )
    q.write_parquet(WORK / "query.parquet")
    report = dict(
        donors=len(don),
        held_included=heldq["doc"].n_unique(),
        max_donor=int(don["timestamp"].max()),
        min_held=int(held["timestamp"].min()),
        postings=total,
        query_rows=len(q),
        terms=len(term),
    )
    (HERE / "inventory.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
