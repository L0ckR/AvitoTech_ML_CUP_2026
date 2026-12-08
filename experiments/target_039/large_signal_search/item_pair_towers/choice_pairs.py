"""Measure transfer of frozen item-to-item similarity on actual neighboring positive and negative candidates."""

import json
import numpy as np
import polars as pl
from .data import HERE, WORK
from .evaluate import KEY, FEATURES
from ..organic_choices.evaluate import baselines
from ..choice_expert.evaluate import FIT_END, TUNE_END, components
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import HERE as COV, apply


def main():
    raw, _, _, models, _ = baselines()
    keys, old, new = arrays("val")
    g = pl.read_parquet(WORK / "events32-val/keys.parquet")
    v = pl.read_parquet(WORK / "neural2/val-scores2.parquet")
    assert keys.cast(raw.select(KEY).schema).equals(raw.select(KEY))
    for table in [v, g]:
        assert (
            table.select(*KEY, "target")
            .cast(raw.select(*KEY, "target").schema)
            .equals(raw.select(*KEY, "target"))
        )
    f, i, y, t = (
        raw[k].to_numpy() for k in ("feed_id", "item_id", "target", "timestamp")
    )
    b = apply(
        models["choice_release"],
        old,
        new,
        f,
        json.loads((COV / "submission.json").read_text())["calibration"],
    )
    category = g["category_id"].to_numpy()
    st, n = components(f)
    # All rules use fixed score distances and complete same-category candidates. An item can be
    # a rival for two positives in the same slate, so all pairs in a feed receive total weight one.
    raw_all = v["raw_history_all"].to_numpy()
    terms = {
        "released": b,
        **{k: v[k + "_history_all"].to_numpy() for k in ["raw", "real", "sham"]},
    }
    ms = {}
    pairs = []
    for a, ln in zip(st, n):
        if t[a] <= FIT_END:
            continue
        rr = np.arange(a, a + ln)
        neg = rr[(y[rr] == 0) & (raw_all[rr] != 0)]
        for p in rr[(y[rr] > 0) & (raw_all[rr] != 0)]:
            valid = neg[
                (category[neg] == category[p])
                & (np.abs(b[neg] - b[p]) <= 0.15)
                & (np.abs(raw_all[neg] - raw_all[p]) <= 0.05)
            ]
            if not len(valid):
                continue
            best = valid[np.lexsort((i[valid], np.abs(b[valid] - b[p])))[0]]
            pairs.append((p, best))
    p, q = np.asarray(pairs).T
    for wave, mask in [("early", t[p] <= TUNE_END), ("late", t[p] > TUNE_END)]:
        a, k = p[mask], q[mask]
        _, ix = np.unique(f[a], return_inverse=True)
        w = 1.0 / np.bincount(ix)[ix]
        ms[wave] = dict(
            pairs=len(a),
            feeds=len(np.unique(f[a])),
            mean_abs_baseline_gap=float(np.average(abs(b[a] - b[k]), weights=w)),
            accuracy={
                m: float(
                    np.average(
                        (scores[a] > scores[k]) + 0.5 * (scores[a] == scores[k]),
                        weights=w,
                    )
                )
                for m, scores in terms.items()
            },
        )
    (HERE / "choice-pairs.json").write_text(json.dumps(ms, indent=2) + "\n")
    print(ms)


if __name__ == "__main__":
    main()
