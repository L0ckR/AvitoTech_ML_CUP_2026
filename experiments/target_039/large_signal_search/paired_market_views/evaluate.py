"""Measure full-list changes and resolve same-category choices among deeply ranked items."""

import numpy as np
import polars as pl

from .score import NAMES
from .stage import ARCHIVE, WORK, save
from ..parallel_choice_modes.nominations import no_label_ranks
from ..target_guided_updates.evaluate import assess, compare, official_scorer

GRID = (0, 1 / 32, 1 / 16, 1 / 8, 1 / 4)


def pairs(rank, cat, supported, off, i):
    pairs = []
    for a, b in zip(off[:-1], off[1:]):
        ids = np.arange(a, b)[supported[a:b]]
        order = np.lexsort((i[ids], rank[ids], cat[ids]))
        ids = ids[order]
        j = 0
        while j + 1 < len(ids):
            p, n = ids[j : j + 2]
            if (
                cat[p] == cat[n]
                and rank[n] - rank[p] <= 10
                and (rank[p] > 30) == (rank[n] > 30)
            ):
                pairs.append((p, n))
                j += 2
            else:
                j += 1
    return np.array(pairs, dtype="i4").T


def main():
    d = dict(np.load(ARCHIVE))
    f, i, b, y, off = (d[k] for k in ("f", "i", "b", "y", "off"))
    sizes = np.diff(off)
    eval_masks = {k: np.repeat(d[k], sizes) for k in ("cal", "early", "late")}
    scores = np.load(WORK / "val-scores.npy")
    support = np.load(WORK / "val-support.npy")[:, 0]
    rank = no_label_ranks(b, f, i, off[:-1], sizes)[0]
    experts = pl.read_parquet("/tmp/avito-cross-source-stack/strong-val.parquet")
    np.testing.assert_array_equal(experts["feed_id"], f)
    np.testing.assert_array_equal(experts["item_id"], i)
    nominated = np.zeros(len(i), bool)
    for k in ("r02_source", "catboost_source", "hstu_source"):
        nominated |= (
            no_label_ranks(experts[k].to_numpy(), f, i, off[:-1], sizes)[1] <= 10
        )
    cats = np.load("/tmp/avito-supervised-item-identity/trajectory-choice/val/cat.npy")
    np.testing.assert_array_equal(
        np.load("/tmp/avito-supervised-item-identity/trajectory-choice/val/item.npy"), i
    )
    a, n = pairs(rank, cats, support, off, i)
    assert (
        np.array_equal(f[a], f[n])
        and np.array_equal(cats[a], cats[n])
        and len(np.unique(np.r_[a, n])) == 2 * len(a)
    )

    def rms(v):
        v = v.astype("f8")
        v -= np.repeat(np.add.reduceat(v, off[:-1]) / sizes, sizes)
        return float(
            np.sqrt((np.add.reduceat(v * v, off[:-1]) / sizes)[d["fit"]].mean())
        )

    scale = rms(b)
    factor = np.array([scale / rms(v) for v in scores.T])
    factor[1] = factor[0]
    judge = official_scorer()
    refs = {k: assess(b[m], f[m], i[m], y[m], judge) for k, m in eval_masks.items()}

    def evaluate(w, c, weight, official=False):
        m = eval_masks[w]
        sc = (b[m].astype("f8") + weight * factor[c] * scores[m, c]).astype("f4")
        return assess(sc, f[m], i[m], y[m], judge if official else None)

    cal = {
        k: [
            float((evaluate("cal", c, v)["ndcg"] - refs["cal"]["ndcg"]).mean())
            for v in GRID
        ]
        for c, k in enumerate(NAMES)
    }
    chosen = {k: GRID[int(np.argmax(v))] for k, v in cal.items()}
    report = {}
    for wave, m in eval_masks.items():
        wave_s = d[wave]
        ref = refs[wave]
        contrasts = {}
        for tag, ws in (
            ("selected", chosen),
            ("matched", dict.fromkeys(NAMES, chosen["conditional"])),
            ("fixed_eighth", dict.fromkeys(NAMES, 1 / 8)),
        ):
            values = {k: evaluate(wave, c, ws[k], True) for c, k in enumerate(NAMES)}
            out = {k: compare(v, ref, y[m]) for k, v in values.items()}
            out["real_vs_sham"] = compare(values["conditional"], values["sham"], y[m])
            out["real_vs_history"] = compare(
                values["conditional"], values["history_only"], y[m]
            )
            contrasts[tag] = out
        q = {}
        for subset, inside in (
            ("all", np.ones(len(a), bool)),
            ("deep", rank[a] > 30),
            ("deep_and_nominated", (rank[a] > 30) & (nominated[a] | nominated[n])),
        ):
            good = m[a] & inside
            discord = good & (y[a] != y[n])
            lhs = a[discord]
            rhs = n[discord]
            orientation = y[lhs].astype(float) - y[rhs]
            rec = {
                "pairs": int(good.sum()),
                "discordant": len(lhs),
                "parent_correct": int((orientation > 0).sum()),
            }
            for c, k in enumerate(NAMES):
                delta = (scores[lhs, c] - scores[rhs, c]) * orientation
                rec[k] = {
                    "correct": int((delta > 0).sum()),
                    "ties": int((delta == 0).sum()),
                }
            q[subset] = rec
        # With known labels, supported nominees at depth could be put first/last while preserving the order of all others.
        deep_nom = support & nominated & (rank > 30)
        oracle = b[m].astype("f8")
        boost = float(np.ptp(oracle) + 1)
        oracle += deep_nom[m] * boost * (2 * y[m].astype(float) - 1)
        yes = assess(oracle, f[m], i[m], y[m], judge)
        report[wave] = dict(
            feeds=int(wave_s.sum()),
            base=float(ref["ndcg"].mean()),
            supported=int((m & support).sum()),
            deep_positives=int((m & (rank > 30) & (y > 0)).sum()),
            supported_deep_positives=int((m & support & (rank > 30) & (y > 0)).sum()),
            deep_nominees=int((m & deep_nom).sum()),
            deep_nominee_positives=int((m & deep_nom & (y > 0)).sum()),
            deep_nominee_label_oracle=compare(yes, ref, y[m])["delta"],
            choices=q,
            comparisons=contrasts,
        )
    ok = chosen["conditional"] > 0 and all(
        report[w]["comparisons"]["matched"][k]["delta"] > 0
        for w in ("early", "late")
        for k in ("conditional", "real_vs_sham")
    )
    save(
        "results",
        dict(
            cal=cal,
            grid=GRID,
            selected=chosen,
            scales=factor.tolist(),
            waves=report,
            eligible_for_test=bool(ok),
        ),
    )
    for w in report:
        print(
            w,
            chosen["conditional"],
            report[w]["comparisons"]["selected"]["conditional"]["delta"],
            flush=True,
        )


if __name__ == "__main__":
    main()
