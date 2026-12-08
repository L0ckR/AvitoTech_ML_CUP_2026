"""Last available train embedding of each ID in the permitted catalog roster."""

import json
import numpy as np
import polars as pl
from ..dec04_ensemble.mixer import HOST
from ..dec04_signal.competition import FLAT, load
from ..dec04_signal.semantic import bank

CAT = HOST / "dec04_catalog"
OUT = HOST / "dec05_item_motion"


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    roster = np.load(CAT / "source-feed-indices.npy")
    off = np.load(CAT / "source-offsets.npy")
    inv = np.load(CAT / "source-item.npy", mmap_mode="r")
    item = np.load(CAT / "item-ids.npy", mmap_mode="r")
    tab = pl.read_parquet(FLAT / "train/feeds.parquet")[roster]
    t = tab["timestamp"].to_numpy()
    raw_off = tab["cand_off"].to_numpy()
    ns = tab["M"].to_numpy()
    assert (
        len(roster) == 596680
        and np.all(np.diff(t) >= 0)
        and np.array_equal(ns, np.diff(off))
    )
    cur = [
        pl.read_parquet(FLAT / d / "feeds.parquet", columns=["timestamp", "user_id"])
        for d in ("val", "test")
    ]
    assert all(t.max() < a["timestamp"].min() for a in cur)
    users = np.concatenate([a["user_id"].to_numpy() for a in cur])
    assert not np.isin(tab["user_id"].to_numpy(), users[users > 0]).any()
    old_last = np.full(len(item), -1, "i4")
    old_min = np.full(len(item), np.iinfo("i4").max, "i4")
    old_max = np.full(len(item), -1, "i4")
    idx = load("train", "cand_emb_idx")
    rid = load("train", "cand_item_id")
    for s in range(0, len(ns), 8192):
        sizes = ns[s : s + 8192]
        local_off = sizes.cumsum() - sizes
        rr = np.repeat(raw_off[s : s + len(sizes)] - local_off, sizes) + np.arange(
            sizes.sum()
        )
        dest = np.arange(off[s], off[s + len(sizes)], dtype="i4")
        j = inv[dest]
        np.testing.assert_array_equal(rid[rr[::113]], item[j[::113]])
        old = idx[rr]
        ok = old >= 0
        np.maximum.at(old_last, j[ok], dest[ok])
        np.minimum.at(old_min, j[ok], old[ok])
        np.maximum.at(old_max, j[ok], old[ok])
    keep = old_last >= 0
    srcpos = old_last[keep]
    f = np.searchsorted(off, srcpos, side="right") - 1
    row = raw_off[f] + srcpos - off[f]
    idxout = np.full(len(item), -1, "i4")
    idxout[keep] = idx[row]
    times = np.zeros(len(item), "i4")
    times[keep] = t[f]
    assert idxout.max() < len(bank("train"))
    np.save(OUT / "train-index.npy", idxout)
    np.save(OUT / "last-time.npy", times)
    r = dict(
        roster_feeds=len(roster),
        raw_candidates=int(off[-1]),
        items=len(item),
        mapped_items=int(keep.sum()),
        same_id_multiple_indices=int(np.sum(keep & (old_min != old_max))),
        max_timestamp=int(t.max()),
        source="dec04_catalog/source-feed-indices.npy, exact item ID, latest eligible train occurrence",
    )
    (OUT / "catalog.json").write_text(json.dumps(r, indent=2) + "\n")
    print(r, flush=True)


if __name__ == "__main__":
    main()
