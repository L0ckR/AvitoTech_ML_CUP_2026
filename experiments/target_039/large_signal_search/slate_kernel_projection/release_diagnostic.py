"""Audit the declared release rule without fitting or changing its scores."""

import json

import numpy as np

from .pairs import source
from .stage import ARCHIVE, HERE, WORK, save
from ..target_guided_updates.evaluate import assess, official_scorer


def main():
    d = dict(np.load(ARCHIVE))
    f, i, b, y, off = (d[k] for k in ("f", "i", "b", "y", "off"))
    pairs = np.load(WORK / "pairs.npy")
    weights = json.loads((HERE / "pairs.json").read_text())
    alpha = weights["protected_pair_weights"]["conditional"]
    assert alpha == 0.125
    z = source(d)["conditional"]
    a, v = pairs.T
    sel = (b[a] - b[v]) * (b[a] - b[v] + alpha * (z[a] - z[v])) < 0
    a, v = a[sel], v[sel]
    assert np.array_equal(f[a], f[v]) and len(np.unique(np.r_[a, v])) == 2 * len(a)
    ref = assess(b, f, i, y)
    head = (ref["rank"][a] == 1) | (ref["rank"][v] == 1)
    predictions = {}
    for name, subset in (
        ("all", np.ones(len(a), bool)),
        ("top1", head),
        ("other", ~head),
    ):
        score = b.copy()
        aa, vv = a[subset], v[subset]
        score[aa], score[vv] = b[vv], b[aa]
        predictions[name] = score
    table = json.loads((HERE.parent / "source_audit/lengths.json").read_text())["bins"]
    size = np.diff(off)
    report = {}
    for wave in ("early", "late"):
        fm = d[wave]
        m = np.repeat(fm, size)
        ref = assess(b[m], f[m], i[m], y[m], official_scorer())["ndcg"]
        gain = {
            k: assess(s[m], f[m], i[m], y[m], official_scorer())["ndcg"] - ref
            for k, s in predictions.items()
        }
        np.testing.assert_allclose(
            gain["all"], gain["top1"] + gain["other"], atol=1e-10
        )
        g = gain["all"]
        expected = weights["periods"][wave]["arms"]["conditional"]["pairs_weight"][
            "exact"
        ]["delta"]
        np.testing.assert_allclose(g.mean(), expected, atol=1e-12)
        bins = []
        for row in table:
            take = (size[fm] >= row["lo"]) & (size[fm] <= row["hi"])
            assert np.any(take)
            bins.append(
                dict(
                    lo=row["lo"],
                    hi=row["hi"],
                    feeds=int(take.sum()),
                    delta=float(g[take].mean()),
                    public_weight=row["public_weight"],
                )
            )
        report[wave] = {
            "feeds": int(fm.sum()),
            "gain": float(g.mean()),
            "top1_swaps_gain": float(gain["top1"].mean()),
            "other_swaps_gain": float(gain["other"].mean()),
            "gain_drop_one_most_helped_feed": float((g.sum() - g.max()) / (len(g) - 1)),
            "gain_drop_one_most_hurt_feed": float((g.sum() - g.min()) / (len(g) - 1)),
            "gain_public_length_weighted": float(
                sum(r["delta"] * r["public_weight"] for r in bins)
            ),
            "lengths": bins,
        }
    save("release_diagnostic", report)
    for w, row in report.items():
        print(w, {k: v for k, v in row.items() if k != "lengths"})


if __name__ == "__main__":
    main()
