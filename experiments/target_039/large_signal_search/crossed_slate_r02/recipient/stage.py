"""Select past buyers from overlap on the other half of each official slate."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from ...shared_assortment.stage import FILES, WORK as BANK

WORK = Path("/tmp/avito-r02-recipient")
HERE = Path(__file__).resolve().parent
HISTORY = ["history__" + name for name in ("item_id", "item_id__embedding_idx",
                                           "category_id", "event_type", "event_source")]
PERSON = ["feed_id", "user_id", "timestamp", "user_embedding", *HISTORY]
RECORD = np.dtype([(name, "<i4") for name in ("q", "half", "arm", "doc", "hits")] + [("weight", "<f4")])


def assignments():
    query = (pl.scan_parquet(BANK / "query.parquet").filter(pl.col("wave") == "v")
             .group_by("q").agg(pl.first("feed_id"), pl.first("user_id"), pl.first("timestamp"),
                                pl.len().alias("size")).sort("q").collect())
    donors = pl.read_parquet(BANK / "donors.parquet").sort("doc")
    neighbors = np.memmap(BANK / "neighbors.bin", mode="r", dtype=RECORD)
    wanted = np.isin(neighbors["q"], query["q"].to_numpy())
    rows = neighbors[wanted]
    code = rows["q"].astype("i8") * 2 + rows["half"]
    assert (np.diff(code) >= 0).all()
    best = rows[np.r_[True, np.diff(code) != 0]]
    keys = np.repeat(query["q"].to_numpy(), 2) * 2 + np.tile([0, 1], len(query))
    indices = np.searchsorted(keys, best["q"].astype("i8") * 2 + best["half"])
    match = np.full(len(keys), -1, "i4")
    match[indices] = best["doc"]
    hits = np.zeros(len(keys), "i4")
    hits[indices] = best["hits"]
    sham = np.full_like(match, -1)
    rng = np.random.default_rng(110329)
    size = np.repeat(query["size"].to_numpy(), 2)
    strata = np.digitize(size, [50, 120]) * 4 + (hits > 1) * 2 + keys % 2
    for group in np.unique(strata[indices]):
        ix = rng.permutation(np.flatnonzero((strata == group) & (match >= 0)))
        # A derangement with the exact same multiset of donor snapshots.
        ix = ix[np.argsort(match[ix], kind="stable")]
        _, counts = np.unique(match[ix], return_counts=True)
        shift = max(len(ix) // 2, int(counts.max()))
        assert counts.max() * 2 <= len(ix)
        sham[ix] = match[np.roll(ix, shift)]
    valid = match >= 0
    assert (match[valid] != sham[valid]).all() and (sham[~valid] == -1).all()
    assert donors["timestamp"].max() < query["timestamp"].min()
    assert not np.intersect1d(query["user_id"].filter(query["user_id"] > 0), donors["user_id"]).size
    def feed(doc):
        return np.where(valid, donors["feed_id"].to_numpy()[doc], -1)
    plan = pl.DataFrame(dict(feed_id=np.repeat(query["feed_id"].to_numpy(), 2),
                             half=keys % 2, hits=hits, matched=feed(match), sham=feed(sham)))
    plan.write_parquet(WORK / "assignments.parquet")
    return plan, dict(query_feeds=len(query), covered_halves=int(valid.sum()),
                      two_or_more_matches=int((hits >= 2).sum()), total_halves=len(valid),
                      donor_bank=len(donors), latest_donor=int(donors["timestamp"].max()),
                      earliest_query=int(query["timestamp"].min()))


def main():
    WORK.mkdir(exist_ok=True)
    plan, audit = assignments()
    selected = np.unique(plan["matched"].to_numpy())
    selected = selected[selected >= 0]
    assert np.array_equal(selected, np.unique(plan["sham"].filter(plan["sham"] >= 0)))
    parts = []
    ids = pl.Series(selected).implode()
    for file in FILES:
        frame = (pl.scan_parquet(file).filter(pl.col("feed_id").is_in(ids)).select(PERSON).collect())
        if len(frame):
            parts.append(frame)
    snapshots = pl.concat(parts).sort("feed_id")
    np.testing.assert_array_equal(snapshots["feed_id"], selected)
    assert snapshots["user_id"].n_unique() == len(selected)
    snapshots.write_parquet(WORK / "snapshots.parquet", compression="zstd")
    audit["snapshots"] = len(snapshots)
    (HERE / "stage.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(audit, flush=True)


if __name__ == "__main__":
    main()
