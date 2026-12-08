"""Count positive/negative item-history pairs exactly, backing off one side to a content cluster."""

import argparse
import json

import numba as nb
import numpy as np
import polars as pl
from .competition import FLAT, OUT, load
from .semantic import bank, codes
from .collaborative import DISK, roster

STORE = DISK.parent / "exact-pairs"
DEPTH = 20


@nb.njit
def pair_rows(ids, co, cn, ho, hn, hi, hist_type, targets, pos):
    # At most six positive items per training example, with two independently chosen negatives.
    cap = len(ids) * 6 * 3
    candidate = np.empty(cap, "i8")
    outcomes = np.empty(cap, "i1")
    queries = np.empty((len(ids), DEPTH), "i8")
    queries[:] = -1
    feed = np.empty(cap, "i4")
    groups = np.empty(cap, "i2")
    w = 0
    for a, i in enumerate(ids):
        n = cn[i]
        h = hn[i]
        base = int(co[i])
        hbase = int(ho[i])
        pids = np.flatnonzero(targets[base : base + n] > 0)
        neg = np.flatnonzero(targets[base : base + n] == 0)
        q = 0
        for j in range(min(96, h)):
            if q >= DEPTH:
                break
            if q >= 14 and hist_type[hbase + j] == 1:
                continue
            hit = hi[hbase + j]
            if hit <= 0:
                continue
            repeated = False
            for u in range(q):
                if hi[queries[a, u]] == hit:
                    repeated = True
                    break
            if repeated:
                continue
            queries[a, q] = hbase + j
            q += 1
        if len(neg) == 0 or len(pids) == 0 or not q:
            continue
        take = min(6, len(pids))
        for k in range(take):
            c = pids[k * len(pids) // take]
            pc = pos[base + c]
            # Nearest nonclicked displayed position, random tie direction; uniform alternative as second negative.
            seed = (i * 100003 + k * 7867 + 3001) % 2147483647
            nei = neg[0]
            bd = 1e15
            for nc in neg:
                delta = abs(pos[base + nc] - pc)
                noise = ((nc * 103991 + seed) % 1009) / 1010.0
                if delta + noise < bd:
                    bd = delta + noise
                    nei = nc
            uni = neg[seed % len(neg)]
            for choice, kind in ((c, 1), (nei, 0), (uni, 0)):
                candidate[w] = base + choice
                outcomes[w] = kind
                feed[w] = a
                groups[w] = q
                w += 1
    return candidate[:w], outcomes[:w], feed[:w], groups[:w], queries


def content_codes(split, ix, hist, book):
    kind = "hist_" if hist else "cand_"
    eid = load(split, kind + "emb_idx")
    cat = load(split, kind + "category_id")
    x = np.empty(len(ix), "i2")
    b = bank(split)
    for i in range(0, len(ix), 32768):
        s = slice(i, i + 32768)
        idx = ix[s]
        x[s] = codes(b, eid[idx], cat[idx], book)
    return x


@nb.njit
def joint_keys(c, ctx, feed, ns, offset):
    key = np.empty(offset[-1] + ns[-1], "u8")
    for l in range(len(c)):
        a = np.uint64(c[l])
        q = feed[l]
        p = offset[l]
        for j in range(ns[l]):
            key[p + j] = (a << np.uint64(32)) | np.uint64(ctx[q, j])
    return key


def aggregate(tag, left, right, feed, ns, y):
    start = np.cumsum(ns, dtype="i8") - ns
    key = joint_keys(left, right, feed, ns, start)
    value = np.repeat(y, ns)
    offset = np.argsort(key, kind="stable")
    key = key[offset]
    value = value[offset]
    del offset
    grouped = np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1]
    pos = np.add.reduceat(value, grouped, dtype="i4")
    count = np.diff(np.r_[grouped, len(key)]).astype("i4")
    uniq = key[grouped]
    assert np.max(count) < 2**31
    # Pairs seen exactly once stay in the table for smoothing cold evidence.
    np.save(STORE / (tag + "-keys.npy"), uniq)
    np.save(
        STORE / (tag + "-counts.npy"), np.column_stack([pos, count - pos]).astype("i4")
    )
    print(tag, len(key), len(uniq), flush=True)


def build():
    STORE.mkdir(exist_ok=True, parents=True)
    frame, ids = roster()
    co, cn, ho, hn = [frame[f].to_numpy() for f in ("cand_off", "M", "hist_off", "H")]
    ci, hi, ht, t, p = [
        load("train", f)
        for f in (
            "cand_item_id",
            "hist_item_id",
            "hist_event_type",
            "cand_target",
            "cand_pos",
        )
    ]
    c, y, feed, ns, q = pair_rows(ids, co, cn, ho, hn, hi, ht, t, p)
    print("observations", len(c), int(y.sum()), int(ns.sum()), flush=True)
    book = np.load(OUT / "semantic-centroids.npy")
    qc = np.zeros_like(q, dtype="i2")
    valid = q >= 0
    qc[valid] = content_codes("train", q[valid], True, book)
    cc = content_codes("train", c, False, book)
    hid = np.zeros_like(q, dtype="i4")
    hid[valid] = hi[q[valid]]
    cid = ci[c]
    for name, l, r in [
        ("id-id", cid, hid),
        ("code-id", cc, hid),
        ("id-code", cid, qc),
        ("code-code", cc, qc),
    ]:
        aggregate(name, l, r, feed, ns, y)
    info = {
        "feeds": len(ids),
        "pairs": int(ns.sum()),
        "clicked_observations": int(y.sum()),
        "negative_observations": int(len(y) - y.sum()),
        "train_fidx_sha256": json.loads((DISK / "receipt.json").read_text())[
            "train_fidx_sha256"
        ],
        "controls": "One near-position nonclick and one random nonclick per click, up to 6 clicks per feed.",
    }
    (STORE / "receipt.json").write_text(json.dumps(info, indent=2) + "\n")


def lookup(keys, counts, wanted):
    p = np.searchsorted(keys, wanted)
    p = np.minimum(p, len(keys) - 1)
    good = keys[p] == wanted
    v = counts[p].copy()
    v[~good] = 0
    return v


def evaluate(split):
    book = np.load(OUT / "semantic-centroids.npy")
    frame = pl.read_parquet(FLAT / split / "feeds.parquet")
    n, h, co, ho = [frame[f].to_numpy() for f in ("M", "H", "cand_off", "hist_off")]
    ci, hi, ht = [
        load(split, f) for f in ("cand_item_id", "hist_item_id", "hist_event_type")
    ]
    nfeats = 5
    prepared = {
        name: (
            np.load(STORE / (name + "-keys.npy")),
            np.load(STORE / (name + "-counts.npy")),
        )
        for name in ("id-id", "code-id", "id-code", "code-code")
    }
    arr = np.lib.format.open_memmap(
        STORE / (split + "-exact.npy"),
        mode="w+",
        dtype="f4",
        shape=(len(ci), nfeats * len(prepared)),
    )
    coverage = [0] * 4
    cc = content_codes(split, np.arange(len(ci)), False, book)
    hc = content_codes(split, np.arange(len(hi)), True, book)
    for i in range(len(n)):
        sl = slice(co[i], co[i] + n[i])
        hs = slice(ho[i], ho[i] + min(128, h[i]))
        donor = hi[hs]
        _, keep = np.unique(donor, return_index=True)
        keep = np.sort(keep[donor[keep] > 0])
        t = ht[hs][keep]
        keep = np.r_[keep[:14], keep[14:][t[14:] != 1][:6]]
        if not len(keep):
            continue
        recent = np.exp(-keep / 24).astype("f4")
        for k, (name, (keys, counts)) in enumerate(prepared.items()):
            left = ci[sl] if name.startswith("id-") else cc[sl]
            right = donor[keep] if name.endswith("-id") else hc[hs][keep]
            want = (left.astype("u8")[:, None] << np.uint64(32)) | right.astype("u8")[
                None, :
            ]
            v = lookup(keys, counts, want)
            positive = v[:, :, 0].astype("f4")
            negative = v[:, :, 1].astype("f4") * 0.5
            p = positive.sum(1)
            m = negative.sum(1)
            matched = (positive + negative) > 0
            coverage[k] += int(matched.any(1).sum())
            j = k * nfeats
            arr[sl, j] = np.log1p(p + m)
            arr[sl, j + 1] = np.log((p + 4) / (m + 4))
            arr[sl, j + 2] = np.log(
                ((positive @ recent) + 2) / ((negative @ recent) + 2)
            )
            arr[sl, j + 3] = np.log((positive + 4) / (negative + 4)).max(1)
            arr[sl, j + 4] = matched.mean(1)
    arr.flush()
    print(split, arr.shape, "coverage", [c / len(ci) for c in coverage], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["build", "val", "test"])
    a = p.parse_args()
    build() if a.stage == "build" else evaluate(a.stage)
