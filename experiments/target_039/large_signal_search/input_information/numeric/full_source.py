"""Extend the plateau inventory through the last independent source snapshot of every eligible buyer."""

import numpy as np
from .census import WORK, save
from ...sequential_transducer.data import ROOT


def read(p, n):
    return np.load(p / (n + ".npy"), mmap_mode="r")


def main():
    with np.load(WORK / "numeric.npz") as p:
        terms = np.unique(p["item"])
    lut = np.full(int(terms.max()) + 1, -1, "i4")
    lut[terms] = np.arange(len(terms), dtype="i4")
    sources = sorted((ROOT / "train").glob("[0-9][0-9][0-9]"))
    assert len(sources) == 512
    feed, uid, t = (np.concatenate([read(p, k) for p in sources]) for k in ["feed", "uid", "timestamp"])
    excluded = np.load("/tmp/avito-missing-history-context/exclude.npy")
    assert t.max() < 1790024448
    loc = np.flatnonzero((uid > 0) & ~np.isin(uid, excluded))
    ix = loc[np.lexsort((feed[loc], -t[loc], uid[loc]))]
    u = uid[ix]
    sel = np.r_[True, u[1:] != u[:-1]]
    use = np.zeros(int(feed.max()) + 1, bool)
    use[feed[ix[sel]]] = True
    count = np.zeros(len(terms), "i4")
    total = np.zeros(len(terms), "f8")
    interior = np.zeros(len(terms), "i4")
    seen = 0
    for path in sources:
        size = read(path, "size")
        f = read(path, "feed")
        take = np.repeat(use[f], size)
        ii = read(path, "iid")
        j = lut[np.clip(ii, 0, len(lut) - 1)]
        take &= (j >= 0) & (ii < len(lut)) & (ii > 0)
        loc = np.flatnonzero(take)
        item = j[loc]
        ctx = np.repeat(f, size)[loc]
        tmp = (ctx.astype("u8") << np.uint64(32)) | item.astype("u8")
        _, first = np.unique(tmp, return_index=True)
        item = item[first]
        v = read(path, "x")[loc[first], 4]
        q, inv, n = np.unique(item, return_inverse=True, return_counts=True)
        count[q] += n
        total[q] += np.bincount(inv, weights=v)
        interior[q] += np.bincount(
            inv, weights=((v > np.float32(1 / 62)) & (v < np.float32(61 / 62)))
        ).astype("i4")
        seen += len(v)
    keep = count > 0
    np.savez(
        WORK / "full-f5.npz",
        ids=terms[keep],
        degree=count[keep],
        attr=(total[keep] / count[keep]).astype("f4"),
        interior=interior[keep],
    )
    save(
        "extended-source",
        dict(
            shards=len(sources),
            eligible_buyers=int(use.sum()),
            rows_with_requested_id=seen,
            distinct_listings=int(keep.sum()),
            eval_buyers_excluded=len(excluded),
            source_latest=int(t.max()),
            first_official=1790024448,
        ),
    )
    print("SOURCE F5", int(use.sum()), seen, keep.sum(), flush=True)


if __name__ == "__main__":
    main()
