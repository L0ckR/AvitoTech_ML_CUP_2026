"""Measure the two adapted seeds on original official candidate sets and frozen incumbent composition."""

import argparse
import json
import numpy as np
import polars as pl
from .states import HERE, WORK, SOURCE, SUP, write
from ...order_selected_r02.evaluate import frozen_context, order, mapped, comb
from ...choice_expert.evaluate import (
    ranked_metrics,
    official_scorer,
    TUNE_END,
    BINS,
    transfer,
    components,
    FIT_END,
)
from ...exact_covisits.recent.release import depths


def pairs(f, i, y, code):
    left = []
    right = []
    mass = []
    st, ns = components(f)
    for s, n in zip(st, ns):
        idx = np.arange(s, s + n)
        pos = idx[(y[idx] > 0) & (code[idx] > 0)]
        winners = []
        rivals = []
        for p in pos:
            neg = idx[(y[idx] == 0) & (code[idx] == code[p]) & (i[idx] != i[p])]
            winners.extend([p] * len(neg))
            rivals.extend(neg)
        if winners:
            left.extend(winners)
            right.extend(rivals)
            mass.extend([1.0 / len(winners)] * len(winners))
    return np.asarray(left), np.asarray(right), np.asarray(mass)


def scores(context, active):
    f, i, b, anchor, person, w, old, new, cw, arc = context
    sc = {"incumbent": b}
    median = np.mean([v.astype(float) for v in arc.values()], axis=0)
    archive = mapped(f, i, order(f, i, list(arc.values())), median)
    md = {}
    raw = {}
    for arm in ["zero", "ordered", "shuffled", "input-off"]:
        per = {
            k: np.load(WORK / f"{arm}-{k}.npy") if k in active else arc[k]
            for k in [42, 666]
        }
        rivals = order(f, i, [per[42], per[666], arc[2026]])
        sc["stand_" + arm] = rivals
        md[arm] = mapped(f, i, rivals, median)
        raw[arm] = np.mean([per[k].astype(float) for k in active], axis=0)
        sc["native_" + arm] = raw[arm]
    for arm, aa in md.items():
        for src, ref in [("pure", md["zero"]), ("replace", archive)]:
            sc[src + "_" + arm] = comb(anchor + (aa - ref), person, w, f, old, new, cw)
        sc["full_" + arm] = comb(aa, person, w, f, old, new, cw)
    np.testing.assert_array_equal(sc["pure_zero"], b)
    return sc, raw


def main(active=(42, 666)):
    d, c = frozen_context(WORK / "keys.parquet")
    f, i, y, t = [
        d[k].to_numpy() for k in ["feed_id", "item_id", "target", "timestamp"]
    ]
    sc, raw = scores(c, active)
    coins = np.load(SOURCE / "val-codes.npy")[np.load(SOURCE / "val-candidate.npy")]
    stime = np.repeat(np.load(SUP / "val/timestamp.npy"), np.load(SUP / "val/size.npy"))
    sel = stime > FIT_END
    np.testing.assert_array_equal(np.load(SUP / "val/item.npy")[sel], i)
    coins = coins[sel]
    bins = json.loads(BINS.read_text())["bins"]
    check = official_scorer()
    report = {}
    for nm, mask in [("early", t <= TUNE_END), ("late", t > TUNE_END)]:
        ff, ii, yy = [a[mask] for a in [f, i, y]]
        _, n = components(ff)
        metrics = {}
        rank = {}
        for k, ss in sc.items():
            v = ss[mask].astype("f4")
            metrics[k] = ranked_metrics(v, ff, ii, yy)
            rank[k] = depths(v, ff, ii, yy)
            official = check(pl.DataFrame({"feed_id": ff, "target": yy, "score": v}))[
                "ndcg"
            ]
            np.testing.assert_allclose(
                official, metrics[k][0].mean(), atol=1e-12, rtol=0
            )

        def compare(k, rivals):
            v, o = metrics[k][0], metrics[rivals][0]
            d = v - o
            nt, ot = metrics[k][1], metrics[rivals][1]
            before, after = rank[rivals], rank[k]
            return dict(
                full=float(v.mean()),
                delta=float(d.mean()),
                first_fixed=int(((yy[nt] > 0) & (yy[ot] == 0)).sum()),
                first_lost=int(((yy[nt] == 0) & (yy[ot] > 0)).sum()),
                improved=int((d > 1e-12).sum()),
                worsened=int((d < -1e-12).sum()),
                public_length_delta=transfer(d, n, bins),
                deep_to_top10=int(((yy > 0) & (before > 30) & (after <= 10)).sum()),
                top10_to_deep=int(((yy > 0) & (before <= 10) & (after > 30)).sum()),
                by_length={
                    seg: float(d[sel].mean())
                    for seg, sel in [
                        ("short", n <= 50),
                        ("mid", (n > 50) & (n < 120)),
                        ("long", n >= 120),
                    ]
                },
            )

        arm_results = {k: compare(k, "incumbent") for k in sc}
        ordered_comparison = {}
        for mode in ["pure", "replace", "full", "stand", "native"]:
            for case in ["zero", "shuffled", "input-off"]:
                ordered_comparison[mode + "_vs_" + case] = compare(
                    mode + "_ordered", mode + "_" + case
                )
        winners, rivals, m = pairs(ff, ii, yy, coins[mask])
        acc = {}
        for key in [
            "incumbent",
            "native_zero",
            "native_ordered",
            "native_shuffled",
            "pure_ordered",
        ]:
            z = sc[key][mask]
            margin = z[winners] - z[rivals]
            acc[key] = float(np.average((margin > 0) + 0.5 * (margin == 0), weights=m))
        report[nm] = dict(
            feeds=len(n),
            rows=len(ff),
            arms=arm_results,
            comparisons=ordered_comparison,
            actual_same_code_choices={
                "pairs": len(winners),
                "feeds": len(np.unique(ff[winners])),
                "accuracy": acc,
            },
        )
    name = "results.json" if len(active) == 2 else f"seed-{active[0]}-results.json"
    write(HERE / name, report)
    print(
        {
            nm: {
                k: v["delta"]
                for k, v in row["comparisons"].items()
                if k.startswith("pure_") or k.startswith("native_")
            }
            for nm, row in report.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, choices=[42, 666])
    arg = p.parse_args()
    main((arg.seed,) if arg.seed else (42, 666))
