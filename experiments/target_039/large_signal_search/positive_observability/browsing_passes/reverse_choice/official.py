"""Evaluate first-choice scores from logged ordered pairs on complete randomized menus."""

import numpy as np
import polars as pl

from .source import ARMS, WORK, save
from ....input_information.sequence_negatives.choice_pilot.data import (
    ARCHIVE,
    WORK as FEATURES,
    hash64,
)
from ....target_guided_updates.evaluate import assess, compare, official_scorer

GRID = (0.0, 1 / 32, 1 / 16, 1 / 8, 1 / 4)


def hard_pairs(d, cat, feeds):
    """One hash-selected hit with a score-matched miss in its category per usable feed."""
    f, i, y, b, off = (d[k] for k in ("f", "i", "y", "b", "off"))
    pairs = []
    for j in np.flatnonzero(feeds):
        a, e = off[j : j + 2]
        pos = a + np.flatnonzero(y[a:e])
        key = hash64(
            i[pos].astype("u8") + (np.uint64(f[a]) << np.uint64(32)) + np.uint64(75519)
        )
        for p in pos[np.argsort(key)]:
            neg = a + np.flatnonzero((y[a:e] == 0) & (cat[a:e] == cat[p]))
            if len(neg):
                n = neg[np.lexsort((i[neg], abs(b[neg] - b[p])))[0]]
                pairs.append((p, n))
                break
    return np.asarray(pairs)


def main():
    d = dict(np.load(ARCHIVE))
    f, i, y, b, off = (d[k] for k in ("f", "i", "y", "b", "off"))
    keys = pl.read_parquet(FEATURES / "val-keys.parquet")
    np.testing.assert_array_equal(keys["feed_id"], f)
    np.testing.assert_array_equal(keys["item_id"], i)
    x = np.load(FEATURES / "val-X.npy", mmap_mode="r")
    cat = np.load(FEATURES / "val-cat.npy")
    weights = np.load(WORK / "weights.npz")
    src = {k: np.zeros(len(b), "f8") for k in ARMS}
    for a in range(0, len(b), 40000):
        s = slice(a, a + 40000)
        val = x[s].astype("f8")
        for k in ARMS:
            src[k][s] = val @ weights[k]
    src["personal"] = src["real"] - src["item"]
    src["sham_minus_item"] = src["sham"] - src["item"]
    n = np.diff(off)
    row = {name: np.repeat(d[name], n) for name in ("fit", "cal", "early", "late")}

    def center(z):
        return z - np.repeat(np.add.reduceat(z, off[:-1]) / n, n)

    def rms(z):
        return np.sqrt((np.add.reduceat(z * z, off[:-1]) / n)[d["fit"]].mean())

    scale = rms(center(b.astype("f8")))
    norms = {k: float(rms(center(v))) for k, v in src.items()}
    raw = {k: center(v) * scale / norms[k] for k, v in src.items()}
    masks = {s: row[s] for s in ("cal", "early", "late")}
    judge = official_scorer()
    refs = {s: assess(b[m], f[m], i[m], y[m], judge) for s, m in masks.items()}

    def at(s, k, w, check=False):
        m = masks[s]
        score = (b[m].astype("f8") + w * raw[k][m]).astype("f4")
        return assess(score, f[m], i[m], y[m], judge if check else None)

    curves = {
        k: [float((at("cal", k, w)["ndcg"] - refs["cal"]["ndcg"]).mean()) for w in GRID]
        for k in src
    }
    chosen = {k: GRID[int(np.argmax(v))] for k, v in curves.items()}
    results = {}
    for s in ("early", "late"):
        m = masks[s]
        result = dict(baseline=float(refs[s]["ndcg"].mean()))
        for lab, ws in (
            ("selected", chosen),
            ("equal", {k: chosen["real"] for k in src}),
            ("fixed_eighth", {k: 1 / 8 for k in src}),
        ):
            outcomes = {k: at(s, k, w, True) for k, w in ws.items()}
            result[lab] = {k: compare(a, refs[s], y[m]) for k, a in outcomes.items()}
            for other in ("item", "sham"):
                result[lab]["real_vs_" + other] = compare(
                    outcomes["real"], outcomes[other], y[m]
                )
        plus, neg = hard_pairs(d, cat, d[s]).T
        result["hard_pairs"] = dict(feeds=len(plus))
        for k, score in dict(base=b, **src).items():
            dp = score[plus] - score[neg]
            result["hard_pairs"][k] = dict(
                correct=int((dp > 0).sum()), ties=int((dp == 0).sum())
            )
        results[s] = result
    ok = chosen["real"] > 0 and all(
        r["equal"][k]["delta"] > 0
        for r in results.values()
        for k in ("real", "real_vs_sham", "real_vs_item")
    )
    save(
        "ranking",
        dict(
            grid=GRID,
            rms=norms,
            parent_rms=float(scale),
            calibration=curves,
            selected=chosen,
            waves=results,
            eligible_for_test=bool(ok),
        ),
    )
    print(
        chosen,
        {s: r["selected"]["real"]["delta"] for s, r in results.items()},
        bool(ok),
        flush=True,
    )


if __name__ == "__main__":
    main()
