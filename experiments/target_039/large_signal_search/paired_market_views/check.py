"""Replay profiles from original lists and check the sign of the choice objective."""

import numpy as np
import polars as pl

from .matched import bilinear
from .stage import WORK, COHORT, matrix, read, save
from ..sequential_transducer.stage import inventory


def unit(v):
    den = np.linalg.norm(v)
    return v / den if den > 1e-12 else v * 0


def raw_replay():
    words = read(WORK, "words")
    feed = read(COHORT, "source-feed")
    order = np.argsort(feed)
    rng = np.random.default_rng(8343)
    factor = [dict(np.load(WORK / f"factors-{j}.npz")) for j in range(2)]
    lookup = [{int(k): q for q, k in enumerate(words[t["cols"]])} for t in factor]
    res = [read(WORK, f"res-{j}") for j in range(2)]
    h = [read(WORK, f"hist-{j}") for j in range(2)]
    n = 0
    active = 0
    worst = 0.0
    hist = matrix("train", "demand")
    shown = matrix("train", "shown")
    raw = inventory("train")
    for part in range(0, 512, 64):
        p = raw[part]
        frame = pl.read_parquet(p, columns=["feed_id", "item_id", "history__item_id"])
        ids = frame["feed_id"].to_numpy()
        xx = np.searchsorted(feed[order], ids).clip(max=len(order) - 1)
        ok = np.flatnonzero(feed[order][xx] == ids)
        for row in rng.choice(ok, 4, replace=False):
            r = frame.row(int(row), named=True)
            doc = order[xx[row]]

            def list_indices(raw):
                items = np.unique(np.asarray(raw, "i4"))
                position = np.searchsorted(words, items).clip(max=len(words) - 1)
                return position[words[position] == items]

            hh = list_indices(r["history__item_id"][:128])
            ss = list_indices(r["item_id"])
            for tab, vals in ((hist, hh), (shown, ss)):
                np.testing.assert_array_equal(
                    tab.indices[tab.indptr[doc] : tab.indptr[doc + 1]], vals
                )
            for j, g in enumerate(factor):
                codes = []
                for terms, w, side in (
                    (hh, "hweight", "left"),
                    (ss, "sweight", "right"),
                ):
                    local = [
                        lookup[j][int(words[k])]
                        for k in terms
                        if int(words[k]) in lookup[j]
                    ]
                    probs = g[w][local].astype("f8")
                    codes.append(unit(unit(probs) @ g[side][local].astype("f8")))
                hv, sv = codes
                v = (
                    unit(hv - sv @ g["transfer"] - g["bias"])
                    if hv.any() and sv.any()
                    else hv * 0
                )
                active += int(v.any())
                worst = max(
                    worst,
                    float(np.max(np.abs(v - res[j][doc]))),
                    float(np.max(np.abs(hv - h[j][doc]))),
                )
            n += 1
    assert n == 32 and active > 0 and worst < 1e-5
    return dict(feeds=n, nonzero_views=active, max_abs_error=worst)


def simulated():
    rng = np.random.default_rng(82661)
    x = rng.normal(size=(12000, 4))
    v = rng.normal(size=(len(x), 6))
    weight = rng.normal(size=(4, 6))
    label = np.sign(((x @ weight) * v).sum(1) + rng.normal(size=len(x)))
    # Orient each training comparison with the actual winner on the left, as in the source bank.
    true = bilinear(x[:8000] * label[:8000, None], v[:8000], np.ones(8000))
    vpred = ((x[8000:] @ true) * v[8000:]).sum(1)
    sham = bilinear(
        x[:8000] * label[:8000, None], v[:8000], rng.choice([-1.0, 1.0], size=8000)
    )
    psham = ((x[8000:] @ sham) * v[8000:]).sum(1)
    acc = np.mean(vpred * label[8000:] > 0)
    null = np.mean(psham * label[8000:] > 0)
    assert acc > 0.85 and abs(null - 0.5) < 0.11
    return dict(
        trained=int(8000), tested=4000, correct=float(acc), shuffled_correct=float(null)
    )


if __name__ == "__main__":
    save("audit", dict(replay=raw_replay(), known_interaction=simulated()))
