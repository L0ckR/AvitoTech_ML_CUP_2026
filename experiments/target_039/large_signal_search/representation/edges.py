"""Build cross-buyer directed item-to-choice edges from time-prior production feeds."""

import json
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-directed-choice-transfer")
RAW = Path("/tmp/avito-expand120-20261120/raw-inventory.json")
VAL = Path("/tmp/avito-model-plan/real_val/impressions")
H = "history__item_id"
RECENT = 64


def packed(source, dest):
    return (source.astype(np.uint64) << np.uint64(32)) | dest.astype(np.uint64)


def validation():
    return (
        pl.scan_parquet(sorted(VAL.glob("*.parquet")))
        .select("feed_id", "user_id", "timestamp", "item_id", "target", pl.col(H).list.head(RECENT))
        .sort("feed_id")
        .collect()
    )


def build():
    WORK.mkdir(exist_ok=True)
    raw = list(json.loads(RAW.read_text()).values())
    v = validation()
    allowed_source = set(v.select(pl.col(H).explode(empty_as_null=False).unique()).to_series().drop_nulls())
    allowed_dest = set(v.select(pl.col("item_id").explode().unique()).to_series().drop_nulls())
    source_filter = pl.Series("source", sorted(allowed_source), dtype=pl.Int32)
    dest_filter = pl.Series("item", sorted(allowed_dest), dtype=pl.Int32)
    u = v.filter(pl.col("user_id") > 0)["user_id"].unique()
    production_meta = pl.scan_parquet(raw).select("feed_id", "timestamp", "user_id").collect()
    assert production_meta["timestamp"].max() < v["timestamp"].min()
    first = (
        production_meta.filter((pl.col("user_id") > 0) & ~pl.col("user_id").is_in(u.implode()))
        .sort("timestamp", "feed_id")
        .unique("user_id", keep="first")["feed_id"]
    )
    positives, negatives = [], []
    totals = {"paired_positive_choices": 0, "usable_distinct_users": len(first), "source_shards": len(raw)}
    for n, path in enumerate(raw):
        df = (
            pl.scan_parquet(path)
            .filter(pl.col("feed_id").is_in(first.implode()))
            .select("feed_id", "item_id", "category_id", "pos", "target", pl.col(H).list.head(RECENT))
            .collect()
        )
        rows = (
            df.select("feed_id", "category_id", "item_id", "pos", "target")
            .explode("category_id", "item_id", "pos", "target")
            .sort("feed_id", "category_id", "pos")
        )
        negatives_at = pl.when(pl.col("target") == 0).then(pl.struct("item_id", "pos"))
        pairs = (
            rows.with_columns(
                negatives_at.forward_fill().over("feed_id", "category_id").alias("left"),
                negatives_at.backward_fill().over("feed_id", "category_id").alias("right"),
            )
            .filter((pl.col("target") > 0) & (pl.col("left").is_not_null() | pl.col("right").is_not_null()))
            .with_columns(
                pl.when(
                    pl.col("right").is_null()
                    | (
                        (pl.col("pos") - pl.col("left").struct.field("pos"))
                        <= (pl.col("right").struct.field("pos") - pl.col("pos"))
                    )
                )
                .then(pl.col("left"))
                .otherwise(pl.col("right"))
                .struct.field("item_id")
                .alias("other")
            )
        )
        totals["paired_positive_choices"] += len(pairs)
        anchors = (
            df.select("feed_id", pl.col(H).list.unique().alias("source"))
            .explode("source")
            .filter((pl.col("source") > 0) & pl.col("source").is_in(source_filter.implode()))
        )
        for name, acc in [("item_id", positives), ("other", negatives)]:
            cols = (
                pairs.select("feed_id", pl.col(name).alias("dest"))
                .filter(pl.col("dest").is_in(dest_filter.implode()))
                .unique()
                .join(anchors, on="feed_id")
                .filter(pl.col("source") != pl.col("dest"))
                .select("source", "dest")
            )
            acc.append(packed(cols["source"].to_numpy(), cols["dest"].to_numpy()))
        if n % 16 == 15:
            print("shards", n + 1, "edges", sum(map(len, positives)), sum(map(len, negatives)), flush=True)
    for name, acc in [("positive", positives), ("negative", negatives)]:
        keys, counts = np.unique(np.concatenate(acc), return_counts=True)
        np.savez(WORK / f"{name}.npz", keys=keys, counts=counts.astype(np.int32))
        totals[name + "_pairs"] = int(len(keys))
        totals[name + "_votes"] = int(sum(map(len, acc)))
    (WORK / "build.json").write_text(json.dumps(totals, indent=2))
    print(totals, flush=True)


def query():
    v = validation()
    tables = []
    for name in ("positive", "negative"):
        with np.load(WORK / f"{name}.npz") as a:
            keys = a["keys"]
            counts = a["counts"]
            dest = (keys & np.uint64(0xFFFFFFFF)).astype(np.int32)
            marg = np.bincount(dest.astype(np.int64), weights=counts)
            tables.append((keys, counts, marg))
    records = []
    for feed, items, hist in v.select("feed_id", "item_id", H).iter_rows():
        item = np.asarray(items, dtype=np.int32)
        history = np.array(list(dict.fromkeys(x for x in hist if x > 0)), dtype=np.int32)
        pairs = packed(history[None, :], item[:, None])
        columns = {"feed_id": np.repeat(np.int32(feed), len(item)), "item_id": item}
        for (keys, counts, marg), name in zip(tables, ("pos", "neg")):
            ix = np.searchsorted(keys, pairs).clip(max=len(keys) - 1)
            x = np.where(keys[ix] == pairs, counts[ix], 0)
            columns[name] = x.sum(axis=1).astype(np.float32)
            columns[name + "_sources"] = (x > 0).sum(axis=1).astype(np.float32)
            columns[name + "_recent"] = (
                (x * np.exp(-np.arange(len(history)) / 12)[None, :]).sum(axis=1).astype(np.float32)
            )
            columns[name + "_frequency"] = np.where(
                item < len(marg), marg[item.clip(max=len(marg) - 1)], 0
            ).astype(np.float32)
        records.append(pl.DataFrame(columns))
    out = pl.concat(records).sort("feed_id", "item_id")
    out.write_parquet(WORK / "features.parquet", compression="zstd")
    print("queried", len(out), flush=True)


if __name__ == "__main__":
    build()
    query()
