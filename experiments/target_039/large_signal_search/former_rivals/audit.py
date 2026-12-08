"""Verify earlier wins, vector similarity and daily supply for sampled former opponents from raw files."""

import json
import numpy as np
import polars as pl
from .build import HERE, WORK, SOURCE, EPOCH, FILES, RAW_TRAIN, embeddings


def main():
    raw_ids = np.load(WORK / "ids.npy")
    counts = np.load(WORK / "count.npy", mmap_mode="r")
    roster = pl.read_parquet(SOURCE / "roster.parquet").sort("doc")
    pairs = (
        pl.read_parquet(WORK / "pairs.parquet")
        .filter(pl.col("day") <= 9)
        .sample(n=120, seed=54182)
    )
    wanted = roster[pairs["doc"]].select("feed_id", "user_id", "timestamp")
    need = np.union1d(pairs["winner"].to_numpy(), pairs["loser"].to_numpy())
    if len(need) > 64:
        need = np.sort(np.random.default_rng(2341).choice(need, 64, replace=False))
    checked = np.zeros((len(need), 15), "i8")
    emb = embeddings(RAW_TRAIN)
    metadata = roster["feed_id"].to_numpy()
    assert (np.diff(metadata) > 0).all()
    known = roster["timestamp"].to_numpy() // 86400 - EPOCH
    selected = pairs.with_columns(
        wanted["feed_id"], wanted["user_id"], wanted["timestamp"]
    )
    checked_choices = 0
    for path in FILES:
        df = pl.read_parquet(path, columns=["feed_id", "item_id"])
        q = df["feed_id"].to_numpy()
        idx = np.searchsorted(metadata, q).clip(max=len(metadata) - 1)
        keep = metadata[idx] == q
        chosen = df.filter(pl.Series(keep))
        it = chosen["item_id"].explode().to_numpy()
        row = np.repeat(known[idx[keep]], chosen["item_id"].list.len().to_numpy())
        loc = np.searchsorted(need, it).clip(max=len(need) - 1)
        yes = need[loc] == it
        checked += np.bincount(
            loc[yes] * 15 + row[yes], minlength=checked.size
        ).reshape(checked.shape)
        if not np.isin(q, wanted["feed_id"].to_numpy()).any():
            continue
        cols = [
            "feed_id",
            "item_id",
            "pos",
            "target",
            "category_id",
            "item_id__embedding_idx",
            "user_id",
            "timestamp",
        ]
        full = pl.read_parquet(path, columns=cols).filter(
            pl.col("feed_id").is_in(wanted["feed_id"].implode())
        )
        for feed in full.iter_rows(named=True):
            f = feed["feed_id"]
            for pair in selected.filter(pl.col("feed_id") == f).iter_rows(named=True):
                wi = np.flatnonzero(np.asarray(feed["item_id"]) == pair["winner"])
                lo = np.flatnonzero(np.asarray(feed["item_id"]) == pair["loser"])
                a = next(x for x in wi if feed["pos"][x] == pair["wp"])
                b = next(x for x in lo if feed["pos"][x] == pair["lp"])
                assert feed["target"][a] == 1 and feed["target"][b] == 0
                assert (
                    feed["user_id"] == pair["user_id"]
                    and feed["timestamp"] // 86400 - EPOCH == pair["day"]
                )
                assert any(
                    t and pos > max(pair["wp"], pair["lp"])
                    for pos, t in zip(feed["pos"], feed["target"])
                )
                assert (
                    abs(pair["wp"] - pair["lp"]) <= 8
                    and feed["category_id"][a]
                    == feed["category_id"][b]
                    == pair["category_id"]
                )
                va, vb = (
                    emb[feed["item_id__embedding_idx"][s]].astype("f8") for s in [a, b]
                )
                sim = va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb))
                assert abs(sim - pair["sim"]) < 2e-6
                checked_choices += 1
    np.testing.assert_array_equal(checked, counts[np.searchsorted(raw_ids, need)])
    assert checked_choices == len(pairs)
    report = dict(
        source_pairs=checked_choices,
        daily_rival_series=len(need),
        compared_cells=checked.size,
        total_checked_shows=int(checked.sum()),
    )
    (HERE / "raw-audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
