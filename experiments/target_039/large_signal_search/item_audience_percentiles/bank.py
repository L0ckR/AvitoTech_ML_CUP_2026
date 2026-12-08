"""Build a fixed, label-free cohort of earlier distinct buyers for each item."""

import ctypes
import subprocess
from pathlib import Path
import numpy as np
import polars as pl
from ..shared_assortment.stage import FILES, WORK as ASSORT
from ..witness_choice.stage import WORK as WIT
from ..exact_covisits.release.features import VAL
from ..order_selected_r02.data import write

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-item-audience-percentiles")
FIELDS = ["f1", "f2", "f3", "f4", "f5"]
KEEP = 24


def lib():
    native = HERE / "native.cpp"
    so = WORK / "native.so"
    if not so.exists() or so.stat().st_mtime < native.stat().st_mtime:
        subprocess.run(
            [
                "c++",
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(native),
                "-o",
                str(so),
            ],
            check=True,
        )
    return ctypes.CDLL(str(so))


def call(method, *arrays):
    method(len(arrays[0]), *[ctypes.c_void_p(a.ctypes.data) for a in arrays])


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    native = lib()
    query = (
        pl.concat(
            [
                pl.scan_parquet(WIT / s / "rows.parquet")
                .select("item_id", "category_id")
                .unique()
                .collect()
                for s in ["production", "val"]
            ]
        )
        .filter(pl.col("item_id") > 0)
        .unique("item_id", keep="first")
        .sort("item_id")
    )
    ids = query["item_id"].to_numpy()
    prod = pl.read_parquet(WIT / "production/roster.parquet")
    val = (
        pl.scan_parquet(str(VAL / "*.parquet")).select("timestamp", "user_id").collect()
    )
    others = np.unique(np.r_[prod["user_id"].to_numpy(), val["user_id"].to_numpy()])
    donors = (
        pl.read_parquet(ASSORT / "donors.parquet")
        .filter(~pl.col("user_id").is_in(pl.Series(others).implode()))
        .sort("feed_id")
    )
    assert donors["timestamp"].max() < prod["timestamp"].min() < val[
        "timestamp"
    ].min() and donors["user_id"].n_unique() == len(donors)
    assert not np.intersect1d(donors["user_id"].to_numpy(), others).size
    sl = np.full(max(int(ids[-1]), 111320000) + 1, -1, "i4")
    sl[ids] = np.arange(len(ids), dtype="i4")
    counts = np.zeros(len(ids), "i4")
    priority = np.empty((len(ids), KEEP), "u4")
    times = np.lib.format.open_memmap(
        WORK / "time.npy", mode="w+", dtype="i4", shape=(len(ids), KEEP)
    )
    obs = np.lib.format.open_memmap(
        WORK / "obs.npy", mode="w+", dtype="f4", shape=(len(ids), KEEP, 5)
    )
    don = donors["feed_id"].to_numpy()
    allowed = np.zeros(int(don.max()) + 1, bool)
    allowed[don] = True
    seen = 0
    for j, p in enumerate(FILES):
        raw = pl.read_parquet(p, columns=["feed_id", "timestamp", "item_id", *FIELDS])
        ff = raw["feed_id"].to_numpy()
        good = np.zeros(len(ff), bool)
        valid = (ff >= 0) & (ff < len(allowed))
        good[valid] = allowed[ff[valid]]
        d = raw.filter(pl.Series(good)).explode("item_id", *FIELDS)
        item = d["item_id"].fill_null(-1).to_numpy()
        idx = np.full(len(item), -1, "i4")
        m = (item > 0) & (item < len(sl))
        idx[m] = sl[item[m]]
        k = (
            d.with_columns(pl.Series("k", idx))
            .filter(pl.col("k") >= 0)
            .unique(["feed_id", "k"], keep="first", maintain_order=True)
        )
        c = np.ascontiguousarray(k.select(FIELDS).to_numpy(), dtype="f4")
        call(
            native.collect,
            k["k"].to_numpy(),
            k["feed_id"].to_numpy(),
            k["timestamp"].to_numpy(),
            c,
            counts,
            priority,
            times,
            obs,
        )
        seen += len(k)
        if (j + 1) % 64 == 0:
            print("shards", j + 1, "rows", seen, flush=True)
    assert int(counts.astype("i8").sum()) == seen
    query.write_parquet(WORK / "query.parquet")
    np.save(WORK / "counts.npy", counts)
    times.flush()
    obs.flush()
    write(
        HERE / "bank.json",
        dict(
            shards=len(FILES),
            donor_users=len(donors),
            donor_cutoff=donors["timestamp"].max(),
            first_source=prod["timestamp"].min(),
            first_val=val["timestamp"].min(),
            source_users=len(prod),
            query_items=len(query),
            covered_items=int((counts > 0).sum()),
            at_least_four=int((counts >= 4).sum()),
            retained_observations=int(np.minimum(counts, KEEP).sum()),
            observations=seen,
        ),
    )
    print("bank built", seen, len(query), flush=True)


if __name__ == "__main__":
    main()
