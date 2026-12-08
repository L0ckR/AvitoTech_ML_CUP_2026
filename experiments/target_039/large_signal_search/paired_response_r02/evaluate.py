"""Measure source reweighting in isolation and when adapted r02 orders replace archive ranks."""

import argparse
import json
import numpy as np
import polars as pl
from .data import HERE, WORK, write
from .run import ARMS
from ..order_selected_r02.evaluate import frozen_context, order, mapped, comb
from ..choice_expert.evaluate import (
    ranked_metrics,
    official_scorer,
    TUNE_END,
    BINS,
    transfer,
    components,
)
from ..exact_covisits.recent.release import depths
from ..paired_response_transfer.run import pairs


def predictions(context, phase, active):
    f, i, b, anchor, person, w, old, new, cw, arc = context
    dist = np.mean([v.astype("f8") for v in arc.values()], axis=0)
    md = {}
    sc = {"base": b}
    raw = {}
    for arm in ARMS:
        branches = {
            s: np.load(WORK / f"{phase}-{arm}-{s}.npy") if s in active else arc[s]
            for s in (42, 666)
        }
        rk = order(f, i, [branches[42], branches[666], arc[2026]])
        sc["stand_" + arm] = rk
        md[arm] = mapped(f, i, rk, dist)
        raw[arm] = np.mean([branches[s].astype(float) for s in active], axis=0)
        sc["native_" + arm] = raw[arm]
    original = order(f, i, list(arc.values()))
    md["archive"] = mapped(f, i, original, dist)
    sc["original_r02"] = original
    for arm in ARMS:
        for name, ref in [("pure", "ordinary"), ("replace", "archive")]:
            key = name + "_" + arm
            sc[key] = comb(anchor + (md[arm] - md[ref]), person, w, f, old, new, cw)
        sc["full_" + arm] = comb(md[arm], person, w, f, old, new, cw)
    np.testing.assert_array_equal(sc["pure_ordinary"], sc["base"])
    return sc, raw


def compare(v, o, y, before, after, sz, bins):
    x, xt = v
    z, zt = o
    d = x - z
    return dict(
        ndcg=float(x.mean()),
        delta=float(d.mean()),
        public_length_delta=transfer(d, sz, bins),
        first_fixed=int(((y[xt] > 0) & (y[zt] == 0)).sum()),
        first_lost=int(((y[xt] == 0) & (y[zt] > 0)).sum()),
        improved=int((d > 1e-12).sum()),
        worsened=int((d < -1e-12).sum()),
        deep_to_top10=int(((before > 30) & (after <= 10) & (y > 0)).sum()),
        top10_to_deep=int(((before <= 10) & (after > 30) & (y > 0)).sum()),
        lengths={
            name: float(d[m].mean())
            for name, m in [
                ("short", sz <= 50),
                ("mid", (sz > 50) & (sz < 120)),
                ("long", sz >= 120),
            ]
        },
    )


def main(active=(42, 666)):
    d, context = frozen_context(WORK / "keys.parquet")
    f, i, y, t = [
        d[k].to_numpy() for k in ("feed_id", "item_id", "target", "timestamp")
    ]
    bins = json.loads(BINS.read_text())["bins"]
    judge = official_scorer()
    report = {}
    for phase in ["fresh", "adapted"]:
        sc, raw = predictions(context, phase, active)
        waves = {}
        for wave, mask in [("early", t <= TUNE_END), ("late", t > TUNE_END)]:
            ff, ii, yy = [x[mask] for x in (f, i, y)]
            _, sz = components(ff)
            met = {}
            rnk = {}
            winners, rivals, pair_mass, _ = pairs(d, mask, 91939)
            for k, s in sc.items():
                score = s[mask].astype("f4")
                v, top = ranked_metrics(score, ff, ii, yy)
                check = judge(pl.DataFrame(dict(feed_id=ff, target=yy, score=score)))[
                    "ndcg"
                ]
                np.testing.assert_allclose(check, v.mean(), atol=1e-12, rtol=0)
                met[k] = (v, top)
                rnk[k] = depths(score, ff, ii, yy)
            vv = {}
            for k, o in met.items():
                ref = "base"
                vv[k] = compare(o, met[ref], yy, rnk[ref], rnk[k], sz, bins)
            for mode in ["pure", "replace", "full", "stand", "native"]:
                k = mode + "_true"
                for arm in ["ordinary", "shuffled"]:
                    ref = mode + "_" + arm
                    vv[mode + "_true_minus_" + arm] = compare(
                        met[k], met[ref], yy, rnk[ref], rnk[k], sz, bins
                    )
            for k in ("stand_true", "pure_true", "replace_true", "full_true"):
                vv[k + "_minus_original_r02"] = compare(
                    met[k],
                    met["original_r02"],
                    yy,
                    rnk["original_r02"],
                    rnk[k],
                    sz,
                    bins,
                )
            pair = {}
            wp = pair_mass / pair_mass.sum()
            for arm in ARMS:
                margin = raw[arm][winners] - raw[arm][rivals]
                pair[arm] = dict(
                    pair_accuracy=float(((margin > 0) + 0.5 * (margin == 0)) @ wp),
                    pair_logloss=float(np.logaddexp(0, -margin) @ wp),
                )
            waves[wave] = dict(
                feeds=len(sz),
                candidate_rows=len(ff),
                models=vv,
                raw_logit_real_pair=pair,
                oracle_public_branch=float(
                    (
                        np.maximum.reduce(
                            [met[k][0] for k in ["base", "pure_true", "pure_shuffled"]]
                        )
                        - met["base"][0]
                    ).mean()
                ),
            )
        report[phase] = waves
    dest = "results.json" if len(active) == 2 else f"results-seed-{active[0]}.json"
    write(HERE / dest, report)
    if len(active) == 2:
        inner = pl.read_parquet(WORK / "inner-keys.parquet")
        f_inner, i_inner, y_inner = [
            inner[name].to_numpy() for name in ("feed_id", "item_id", "target")
        ]
        inner_scores = {}
        for phase in ["fresh", "adapted"]:
            inner_scores[phase] = {}
            for arm in ARMS:
                native = np.mean(
                    [
                        np.load(WORK / f"inner-{phase}-{arm}-{seed}.npy").astype(float)
                        for seed in active
                    ],
                    axis=0,
                ).astype("f4")
                values, _ = ranked_metrics(native, f_inner, i_inner, y_inner)
                inner_scores[phase][arm] = float(values.mean())
        write(HERE / "inner.json", inner_scores)
    print(
        {
            ph: {
                wave: [
                    row["models"][k]["delta"]
                    for k in [
                        "pure_true",
                        "pure_true_minus_shuffled",
                        "stand_true_minus_ordinary",
                    ]
                ]
                for wave, row in waves.items()
            }
            for ph, waves in report.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    c = argparse.ArgumentParser()
    c.add_argument("--seed", type=int, choices=[42, 666])
    a = c.parse_args()
    main((a.seed,) if a.seed else (42, 666))
