"""Reconstruct anchor counts from original keys and check the exclusion from transported labels."""

import json
import numpy as np
import polars as pl
from ..dec04_signal.competition import FLAT, load
from .retrieve import OUT, MAX_FREQ, half, loadcat
from .score import permuted


def main():
    rng = np.random.default_rng(128209)
    orig_ids = loadcat("source-feed-indices")
    src = pl.read_parquet(FLAT / "train/feeds.parquet")[orig_ids]
    keys = loadcat("item-ids")
    src_items = loadcat("source-item")
    off = loadcat("source-offsets")
    df = np.load(OUT / "df.npy", mmap_mode="r")
    held = np.load(OUT / "roster.npz")["held"]
    cc = load("train", "cand_category_id")
    train_item = load("train", "cand_item_id")
    raw_pos = load("train", "cand_pos")
    co = src["cand_off"].to_numpy()
    sizes = src["M"].to_numpy()
    ts = src["timestamp"].to_numpy()
    buyers = src["user_id"].to_numpy()
    r = {}
    prev = json.loads((OUT / "retrieval.json").read_text())
    for split in ("held", "val", "test"):
        f = (
            src[held]
            if split == "held"
            else pl.read_parquet(FLAT / split / "feeds.parquet")
        )
        qo = f["cand_off"].to_numpy()
        qsize = f["M"].to_numpy()
        qitem = load("train" if split == "held" else split, "cand_item_id")
        qt = f["timestamp"].to_numpy()
        qu = f["user_id"].to_numpy()
        z = np.load(OUT / f"{split}-neighbors.npz")
        docs = z["docs"]
        matches = z["match"]
        total = 0
        check = 0
        marks = 0
        for i in rng.choice(len(f), min(160, len(f)), replace=False):
            q = qitem[qo[i] : qo[i] + qsize[i]]
            qh = half(q)
            for side in range(2):
                for j, d in enumerate(docs[i, side]):
                    if d < 0:
                        continue
                    assert ts[d] < qt[i] and (buyers[d] == 0 or buyers[d] != qu[i])
                    ir = src_items[off[d] : off[d + 1]]
                    raw = train_item[co[d] : co[d] + sizes[d]]
                    np.testing.assert_array_equal(keys[ir], raw)
                    valid = (df[ir] > 0) & (df[ir] <= MAX_FREQ)
                    num = np.intersect1d(q[qh != side], raw[valid]).size
                    assert num == matches[i, side, j]
                    remaining = ~np.isin(raw, q)
                    ids = raw[remaining]
                    assert not np.intersect1d(q, ids).size
                    if len(ids):
                        cat = cc[co[d] : co[d] + sizes[d]][remaining]
                        perm = permuted(cat, ids, int(d))
                        np.testing.assert_array_equal(
                            np.sort(perm), np.arange(len(ids))
                        )
                        np.testing.assert_array_equal(cat, cat[perm])
                        y = raw_pos[co[d] : co[d] + sizes[d]][remaining]
                        np.testing.assert_array_equal(np.sort(y), np.sort(y[perm]))
                        check += len(ids)
                        marks += int((perm != np.arange(len(ids))).sum())
                    total += 1
        r[split] = dict(
            sampled_query_feeds=min(160, len(f)),
            verified_donor_references=total,
            retained_rows=check,
            placebo_rows_changed=marks,
        )
        prev["splits"][split]["any_anchor"] = int(np.any(docs >= 0, axis=2).sum())
        prev["splits"][split]["single_anchor"] = int((docs[:, :, 3] >= 0).sum())
    (OUT / "audit.json").write_text(json.dumps(r, indent=2) + "\n")
    (OUT / "retrieval.json").write_text(json.dumps(prev, indent=2) + "\n")
    print(r, flush=True)


if __name__ == "__main__":
    main()
