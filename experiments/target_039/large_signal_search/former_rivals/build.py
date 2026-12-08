"""Collect observed former opponents, then exact daily denominators on complete impression lists."""

import json
from pathlib import Path
import numpy as np
import polars as pl
from ..conditional_audience.data import WORK as SOURCE, FILES
from ..market.graph import RAW_TRAIN, embeddings
from ..choice_expert.data import WORK as CHOICE

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-former-rivals")
EPOCH = 20701


def pairs():
    roster = pl.read_parquet(SOURCE / "roster.parquet").sort("doc")
    day = roster["timestamp"].to_numpy() // 86400 - EPOCH
    bank = embeddings(RAW_TRAIN)
    chunks = []
    for p in sorted((SOURCE / "parts").glob("*.parquet")):
        d = pl.read_parquet(p)
        key = ["doc", "category_id"]
        neg = d.filter(pl.col("target") == 0).select(
            *key,
            pl.col("item_id").alias("loser"),
            pl.col("pos").alias("lp"),
            pl.col("item_id__embedding_idx").alias("lx"),
        )
        pos = d.filter(pl.col("target") == 1).select(
            *key,
            pl.col("item_id").alias("winner"),
            pl.col("pos").alias("wp"),
            pl.col("item_id__embedding_idx").alias("wx"),
        )
        both = pos.join(neg, on=key).filter((pl.col("wp") - pl.col("lp")).abs() <= 8)
        w = bank[both["wx"].to_numpy()].astype("f4")
        l = bank[both["lx"].to_numpy()].astype("f4")
        sim = np.einsum("ij,ij->i", w, l) / (
            np.linalg.norm(w, axis=1) * np.linalg.norm(l, axis=1)
        ).clip(1.0)
        both = (
            both.with_columns(
                pl.Series("sim", sim),
                pl.Series("day", day[both["doc"].to_numpy()].astype("i1")),
            )
            .filter(pl.col("sim") >= 0.55)
            .drop("wx", "lx")
        )
        chunks.append(both)
    data = pl.concat(chunks)
    data.write_parquet(WORK / "pairs.parquet")
    print("pairs", len(data), "buyers", data["doc"].n_unique(), flush=True)


def counts():
    roster = pl.read_parquet(SOURCE / "roster.parquet").sort("feed_id")
    f = roster["feed_id"].to_numpy()
    day = (roster["timestamp"].to_numpy() // 86400 - EPOCH).astype("i1")
    assert (np.diff(f) > 0).all() and day.max() == 14
    b = pl.read_parquet(WORK / "pairs.parquet", columns=["winner", "loser"])
    universe = [b["winner"].to_numpy(), b["loser"].to_numpy()]
    for s in ("val", "test"):
        with np.load(CHOICE / (s + ".npz")) as z:
            universe.append(z["item"])
    ids = np.unique(np.concatenate(universe))
    assert ids[0] >= 0
    lookup = np.full(ids[-1] + 1, -1, "i4")
    lookup[ids] = np.arange(len(ids), dtype="i4")
    volume = np.zeros(15, "i8")
    n = np.zeros((len(ids), 15), "u4")
    seen = 0
    for file in FILES:
        frame = pl.read_parquet(file, columns=["feed_id", "item_id"])
        ff = frame["feed_id"].to_numpy()
        r = np.searchsorted(f, ff).clip(max=len(f) - 1)
        keep = f[r] == ff
        r = r[keep]
        frame = frame.filter(pl.Series(keep))
        ii = frame["item_id"].explode().to_numpy()
        which = np.repeat(day[r], frame["item_id"].list.len().to_numpy())
        seen += len(r)
        volume += np.bincount(which, minlength=15)
        good = (ii > 0) & (ii < len(lookup))
        loc = lookup[ii[good]]
        which = which[good]
        keep = loc >= 0
        np.add.at(n, (loc[keep], which[keep]), 1)
    assert seen == len(roster)
    np.save(WORK / "count.npy", n)
    np.save(WORK / "ids.npy", ids)
    np.save(WORK / "volume.npy", volume)
    stats = dict(
        buyers=seen,
        all_candidate_offers=int(volume.sum()),
        indexed_ids=len(ids),
        daily_volume=volume.tolist(),
        source_max_timestamp=int(roster["timestamp"].max()),
        source_min_timestamp=int(roster["timestamp"].min()),
    )
    (HERE / "inventory.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats, flush=True)


if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    pairs()
    counts()
