"""Generalize time-prior cross-buyer choice pairs to dense content codes."""

import json

import numpy as np
import polars as pl
from research.semantic_ids_20261118.quantize import encode, load_vectors, HERE as BOOK_ROOT, TRAIN
from .edges import RAW, VAL, WORK

H = "history__item_id__embedding_idx"
HC = "history__category_id"
IX = "item_id__embedding_idx"
DEPTH = 12
SIZES = (8192, 4096)


class Quantizer:
    def __init__(self, root):
        self.v = load_vectors(root)
        self.cache = np.full(len(self.v), -2, dtype=np.int16)
        with np.load(BOOK_ROOT / "codebooks.npz") as data:
            self.books = (data["first"], data["second"])

    def codes(self, ix, category):
        legit = (ix >= 0) & (ix < len(self.v))
        ids = ix[legit]
        unseen = np.unique(ids[self.cache[ids] == -2])
        for low in range(0, len(unseen), 16384):
            key = unseen[low : low + 16384]
            vals = encode(self.v[key], self.books)
            self.cache[key] = np.where(vals[:, 0] >= 0, vals[:, 0] * 64 + vals[:, 1], -1)
        full = np.full(ix.shape, -1, dtype=np.int32)
        full[legit] = self.cache[ids]
        assert category.max(initial=0) < 128
        return np.where(
            (full >= 0) & (category >= 0), category.astype(np.int32) * 64 + full // 64, -1
        ), full


def history(df, column):
    return np.asarray(
        df.select(
            pl.col(column)
            .list.head(DEPTH)
            .list.concat(pl.lit([-1] * DEPTH))
            .list.head(DEPTH)
            .list.to_array(DEPTH)
        )
        .to_series()
        .to_numpy(),
        dtype=np.int32,
    )


def build():
    raw = list(json.loads(RAW.read_text()).values())
    val = pl.scan_parquet(sorted(VAL.glob("*.parquet"))).select("user_id", "timestamp").collect()
    source = pl.scan_parquet(raw).select("feed_id", "timestamp", "user_id").collect()
    assert source["timestamp"].max() < val["timestamp"].min()
    ids = (
        source.filter((pl.col("user_id") > 0) & ~pl.col("user_id").is_in(val["user_id"].unique().implode()))
        .sort("timestamp", "feed_id")
        .unique("user_id", keep="first")["feed_id"]
    )
    q = Quantizer(TRAIN)
    tabs = [np.zeros((2, n, n), np.int32) for n in SIZES]
    total = 0
    for num, f in enumerate(raw):
        d = (
            pl.scan_parquet(f)
            .filter(pl.col("feed_id").is_in(ids.implode()))
            .select(
                "feed_id",
                "category_id",
                IX,
                "pos",
                "target",
                pl.col(H).list.head(DEPTH),
                pl.col(HC).list.head(DEPTH),
            )
            .collect()
            .with_row_index("loc")
        )
        rows = (
            d.select("loc", "category_id", IX, "pos", "target")
            .explode("category_id", IX, "pos", "target")
            .sort("loc", "category_id", "pos")
        )
        neg = pl.when(pl.col("target") == 0).then(pl.struct(IX, "pos"))
        p = (
            rows.with_columns(
                neg.forward_fill().over("loc", "category_id").alias("l"),
                neg.backward_fill().over("loc", "category_id").alias("r"),
            )
            .filter((pl.col("target") > 0) & (pl.col("l").is_not_null() | pl.col("r").is_not_null()))
            .with_columns(
                pl.when(
                    pl.col("r").is_null()
                    | (
                        (pl.col("pos") - pl.col("l").struct.field("pos"))
                        <= (pl.col("r").struct.field("pos") - pl.col("pos"))
                    )
                )
                .then(pl.col("l"))
                .otherwise(pl.col("r"))
                .struct.field(IX)
                .alias("neg")
            )
        )
        total += len(p)
        h = q.codes(history(d, H), history(d, HC))
        for arm, col in enumerate((IX, "neg")):
            target = q.codes(p[col].to_numpy(), p["category_id"].to_numpy())
            for table, anchor, dest in zip(tabs, h, target):
                a = anchor[p["loc"].to_numpy()]
                ok = (a >= 0) & (dest[:, None] >= 0)
                rr, cc = np.nonzero(ok)
                np.add.at(table[arm], (a[rr, cc], dest[rr]), 1)
        if num % 16 == 15:
            print("semantic fit shards", num + 1, flush=True)
    for n, table in zip(SIZES, tabs):
        np.save(WORK / f"code-{n}.npy", table)
    print("real matched historical choices", total, flush=True)


def query():
    q = Quantizer(VAL.parent)
    tabs = [np.load(WORK / f"code-{n}.npy", mmap_mode="r") for n in SIZES]
    margins = [(table[0].sum(axis=0) + 1) / (table.sum(axis=(0, 1)) + 2) for table in tabs]
    rows = []
    for f in sorted(VAL.glob("*.parquet")):
        d = (
            pl.scan_parquet(f)
            .select(
                "feed_id",
                "item_id",
                "category_id",
                IX,
                pl.col(H).list.head(DEPTH),
                pl.col(HC).list.head(DEPTH),
            )
            .collect()
            .with_row_index("loc")
        )
        flat = d.select("loc", "feed_id", "item_id", "category_id", IX).explode(
            "item_id", "category_id", IX
        )
        target = q.codes(flat[IX].to_numpy(), flat["category_id"].to_numpy())
        h = q.codes(history(d, H), history(d, HC))
        output = flat.select("feed_id", "item_id")
        for level, (table, pref, anchors, des) in enumerate(zip(tabs, margins, h, target)):
            prefix = "c" + str(level) + "_"
            a = anchors[flat["loc"].to_numpy()]
            v = des[:, None]
            valid = (a >= 0) & (v >= 0)
            p = pref[des].clip(0.02, 0.98)[:, None]
            lu = np.log((table[0, a, v] + 16 * p) / (table[1, a, v] + 16 * (1 - p))) - np.log(p / (1 - p))
            strength = np.where(valid, lu, 0)
            count = valid.sum(axis=1).clip(1)
            rec = np.exp(-np.arange(DEPTH) / 4)
            prefix_vals = {
                "prior": np.where(des >= 0, np.log(p / (1 - p))[:, 0], 0),
                "average": strength.sum(1) / count,
                "recent": (strength * rec).sum(1) / ((valid * rec).sum(1).clip(1e-5)),
                "max": np.where(valid.any(1), np.where(valid, strength, -np.inf).max(1), 0),
            }
            output = output.with_columns(
                [pl.Series(prefix + key, vec.astype(np.float32)) for key, vec in prefix_vals.items()]
            )
        rows.append(output)
    pl.concat(rows).sort("feed_id", "item_id").write_parquet(
        WORK / "semantic-features.parquet", compression="zstd"
    )
    print("dense features saved", flush=True)


if __name__ == "__main__":
    build()
    query()
