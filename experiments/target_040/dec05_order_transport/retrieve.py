"""Retrieve earlier candidate sets by disjoint, IDF-weighted exact anchor items."""

import json
import numba as nb
import numpy as np
import polars as pl
from ..dec04_ensemble.mixer import HOST
from ..dec04_signal.competition import FLAT, load
from ..dec04_signal.semantic import rows
from ..dec05_item_motion.features import joined

CAT = HOST / "dec04_catalog"
OUT = HOST / "dec05_order_transport"
MAX_FREQ = 384
TOP_MULTI = 3
TOP_ONE = 2


def loadcat(key):
    return np.load(CAT / (key + ".npy"), mmap_mode="r")


def half(ids):
    return (
        (ids.astype("u8") * np.uint64(11400714819323198485)) >> np.uint64(63)
    ).astype("u1")


@nb.njit
def postings(item, off, use, origoff, rawpos, K):
    count = np.zeros(K, np.int32)
    summed = np.zeros(K, np.float32)
    for i in np.flatnonzero(use):
        s, e = off[i], off[i + 1]
        size = e - s
        ii = item[s:e]
        perm = np.argsort(rawpos[origoff[i] : origoff[i] + size])
        for rank, j in enumerate(perm):
            value = 1 - 2 * (rank + 0.5) / size
            count[ii[j]] += 1
            summed[ii[j]] += value
    offset = np.zeros(K + 1, np.int32)
    offset[1:] = np.cumsum(np.where(count <= MAX_FREQ, count, 0))
    cursor = offset[:-1].copy()
    docs = np.empty(offset[-1], np.int32)
    for i in np.flatnonzero(use):
        for r in range(off[i], off[i + 1]):
            x = item[r]
            if count[x] <= MAX_FREQ:
                docs[cursor[x]] = i
                cursor[x] += 1
    return count, summed, offset, docs


@nb.njit
def find(q, side, starts, df, ptr, docs, D, lengths):
    total = len(starts) - 1
    out = np.full((total, 2, TOP_MULTI + TOP_ONE), -1, np.int32)
    matches = np.zeros_like(out)
    weight = np.zeros((total, 2, TOP_MULTI + TOP_ONE), np.float32)
    n = np.zeros(D, np.int32)
    score = np.zeros(D, np.float32)
    touched = np.empty(D, np.int32)
    for i in range(total):
        for target in range(2):
            end = 0
            for r in range(starts[i], starts[i + 1]):
                x = q[r]
                if side[r] == target or x < 0 or df[x] > MAX_FREQ or df[x] == 0:
                    continue
                idf = np.log((D + 1.0) / (df[x] + 1.0))
                for j in range(ptr[x], ptr[x + 1]):
                    doc = docs[j]
                    if n[doc] == 0:
                        touched[end] = doc
                        end += 1
                    n[doc] += 1
                    score[doc] += idf
            for j in range(end):
                d = touched[j]
                cnt = n[d]
                val = score[d] / (1.0 + 0.004 * lengths[d])
                start = 0 if cnt >= 2 else TOP_MULTI
                stop = TOP_MULTI if cnt >= 2 else TOP_MULTI + TOP_ONE
                # Explicit tie break by source feed index for reproduction independent of posting order.
                for k in range(start, stop):
                    if val > weight[i, target, k] or (
                        val == weight[i, target, k] and d < out[i, target, k]
                    ):
                        for b in range(stop - 1, k, -1):
                            weight[i, target, b] = weight[i, target, b - 1]
                            matches[i, target, b] = matches[i, target, b - 1]
                            out[i, target, b] = out[i, target, b - 1]
                        weight[i, target, k] = val
                        matches[i, target, k] = cnt
                        out[i, target, k] = d
                        break
                n[d] = 0
                score[d] = 0
    return out, matches, weight


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    ids = loadcat("source-feed-indices")
    off = loadcat("source-offsets")
    item = loadcat("source-item")
    keys = loadcat("item-ids")
    orig = pl.read_parquet(FLAT / "train/feeds.parquet")
    src = orig[ids]
    co = src["cand_off"].to_numpy()
    sizes = src["M"].to_numpy()
    users = src["user_id"].to_numpy()
    ts = src["timestamp"].to_numpy()
    cutoff = np.quantile(ts, 0.9)
    past = ts < cutoff
    hold_pool = np.flatnonzero((ts > cutoff) & (sizes >= 12))
    rng = np.random.default_rng(20261205)
    held = np.sort(rng.choice(hold_pool, 5500, replace=False))
    held_users = users[held]
    use = past & ~np.isin(users, held_users[held_users > 0])
    assert ts[use].max() < ts[held].min()
    fit = np.sort(rng.choice(np.flatnonzero(use & (sizes >= 8)), 16000, replace=False))
    # Donor residuals must come from feeds and known buyers excluded from the scalar position teacher.
    known = users[fit]
    use[fit] = False
    use &= ~np.isin(users, known[known > 0])
    assert not np.any(use[fit])
    candidates = load("train", "cand_pos")
    df, summed, ptr, docs = postings(item, off, use, co, candidates, len(keys))
    np.save(OUT / "item-prior.npy", summed / (df + 12.0))
    np.save(OUT / "df.npy", df)
    summary = dict(
        source_feeds=int(use.sum()),
        source_rows=int(sizes[use].sum()),
        source_last_timestamp=int(ts[use].max()),
        held_feeds=len(held),
        held_first_timestamp=int(ts[held].min()),
        roster=int(len(src)),
        teacher_fit_feeds=len(fit),
        splits={},
    )
    all_docs = [fit, held]
    for split in ("held", "val", "test"):
        f = (
            src[held]
            if split == "held"
            else pl.read_parquet(FLAT / split / "feeds.parquet")
        )
        if split != "held":
            u = f["user_id"].to_numpy()
            assert (
                not np.isin(users[use], u[u > 0]).any()
                and ts[use].max() < f["timestamp"].min()
            )
        m = f["M"].to_numpy()
        st = np.r_[0, np.cumsum(m, dtype="i8")]
        rr = rows(f["cand_off"].to_numpy(), m) if split == "held" else slice(None)
        raw = load("train" if split == "held" else split, "cand_item_id")[rr]
        q = joined(raw, keys)
        side = half(raw)
        hits, match, weight = find(q, side, st, df, ptr, docs, len(src), sizes)
        assert np.all(use[hits[hits >= 0]])
        np.savez(OUT / f"{split}-neighbors.npz", docs=hits, match=match, weights=weight)
        summary["splits"][split] = dict(
            feeds=len(m),
            halves=int(hits.shape[0] * 2),
            any_anchor=int(np.any(hits >= 0, axis=2).sum()),
            single_anchor=int((hits[:, :, TOP_MULTI] >= 0).sum()),
            multiple_anchor=int((hits[:, :, 0] >= 0).sum()),
            largest_overlap=int(match.max()),
        )
        all_docs.append(hits[hits >= 0])
        print(split, summary["splits"][split], flush=True)
    sel = np.unique(np.concatenate(all_docs))
    np.savez(OUT / "roster.npz", source_docs=sel, teacher=fit, held=held)
    summary["unique_donor_and_fit_feeds"] = len(sel)
    (OUT / "retrieval.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
