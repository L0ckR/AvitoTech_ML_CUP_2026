"""Audit out-of-buyer and chronological utility of adding exploration labels to val training."""

import json
from pathlib import Path
import numpy as np
from avito_ranker.metrics import ndcg_per_feed
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from ..dec04_stack import scores
from ..dec04_terminal.teacher import normalize
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_e125_packed.panel import json_out
from .train import ARMS, OUT

W = 0.125
GRID = (0.0, 0.03125, 0.0625, 0.125, 0.25)


def evaluate():
    frame, g, labels, test, keys, masks, clean = split_data()
    n = frame["M"].to_numpy().astype("i8")
    tn = test["M"].to_numpy().astype("i8")
    uid, feed = frame["user_id"].to_numpy(), frame["feed_id"].to_numpy()
    y = labels["target"].to_numpy()

    def per(v):
        return ndcg_per_feed(v, y, n.cumsum() - n, n)

    def measured(vo, vt):
        oa, fs = scores.official_report(labels, vo, frame, g, {"all": masks["all"]})
        fa, _ = scores.official_report(
            labels, vt, frame, g, {"early": masks["early"], "late": masks["late"]}
        )
        po, pt = per(vo), per(vt)
        np.testing.assert_allclose(
            [po.mean(), pt[masks["early"]].mean(), pt[masks["late"]].mean()],
            [oa["all"], fa["early"], fa["late"]],
            atol=2e-10,
            rtol=0,
        )
        return {**oa, **fa, "clean_early": float(pt[clean].mean())}, (po, pt), fs

    def paired(x, ref):
        return {
            k: blend.pair(x[i][m], ref[i][m], uid[m], feed[m])
            for i, (k, m) in enumerate([("all", masks["all"]), ("late", masks["late"])])
        }

    rep = dict(
        training=json.loads((OUT / "protocol.json").read_text()),
        standalone={},
        paired={},
        anchors={},
        primary_fixed_share=W,
        secondary_early_grid=GRID,
        early_tune_feeds=int(clean.sum()),
    )
    solo = {}
    parts = {}
    z = {}
    testscore = {}
    for arm in ARMS:
        area = OUT / arm
        vo, vt = [np.load(area / f"{k}-val.npy") for k in ("oof", "forward")]
        solo[arm], parts[arm], rep["organizer"] = measured(vo, vt)
        z[arm] = (normalize(vo, n), normalize(vt, n))
        testscore[arm] = normalize(np.load(area / "test.npy"), tn)
    rep["standalone"] = solo
    rep["paired"] = {
        f"random_minus_{other}": paired(parts["random"], parts[other])
        for other in ("val", "ordered")
    }
    rep["native_length_strata"] = {}
    for length_name, length_mask in (("below_50", n < 50), ("at_least_50", n >= 50)):
        by_wave = {}
        for wave, index in (("all", 0), ("late", 1)):
            keep = masks[wave] & length_mask
            by_wave[wave] = dict(
                feeds=int(keep.sum()),
                random_minus_val=blend.pair(
                    parts["random"][index][keep],
                    parts["val"][index][keep],
                    uid[keep],
                    feed[keep],
                ),
            )
        rep["native_length_strata"][length_name] = by_wave
    for family in ("strict_competitors", "historical"):
        src = OUT.parent / "dec05_gradient/e125"
        a, t, te = [
            normalize(np.load(src / f"{family}-{k}.npy"), m)
            for k, m in [("oof", n), ("temporal", n), ("test", tn)]
        ]
        rc, base, _ = measured(a, t)
        r = rep["anchors"][family] = dict(
            anchor=rc, arms={}, paired_fixed={}, paired_selected={}
        )
        fixed = {}
        selected = {}
        test_mix = {}
        ns = n[clean]
        rows = clean[g]
        ys = y[rows]
        for arm in ARMS:
            vo, vt = z[arm]
            fscore, fixed[arm], _ = measured((1 - W) * a + W * vo, (1 - W) * t + W * vt)
            grid = {
                str(w): float(
                    ndcg_per_feed(
                        (1 - w) * t[rows] + w * vt[rows], ys, ns.cumsum() - ns, ns
                    ).mean()
                )
                for w in GRID
            }
            w = max(GRID, key=lambda w: grid[str(w)])
            vs = (1 - w) * a + w * vo
            future = (1 - w) * t + w * vt
            choice, selected[arm], _ = measured(vs, future)
            r["arms"][arm] = dict(
                fixed=fscore,
                fixed_vs_anchor=paired(fixed[arm], base),
                selection=choice,
                weight=w,
                clean_grid=grid,
                selection_vs_anchor=paired(selected[arm], base),
            )
            if arm == "random":
                test_mix = dict(
                    oof=vs, temporal=future, test=(1 - w) * te + w * testscore[arm]
                )
        for other in ("val", "ordered"):
            r["paired_fixed"][f"random_minus_{other}"] = paired(
                fixed["random"], fixed[other]
            )
            r["paired_selected"][f"random_minus_{other}"] = paired(
                selected["random"], selected[other]
            )
        m = r["arms"]["random"]
        r["release"] = bool(
            m["weight"] > 0
            and m["selection"]["all"] > rc["all"]
            and m["selection"]["late"] > rc["late"]
            and r["paired_fixed"]["random_minus_val"]["late"]["delta_ndcg"] > 0
        )
        w = m["weight"]
        r["paired_at_random_early_weight"] = {}
        if w > 0:
            for other in ("val", "ordered"):
                zv, zt = z[other]
                comparator = (per((1 - w) * a + w * zv), per((1 - w) * t + w * zt))
                r["paired_at_random_early_weight"][other] = paired(
                    selected["random"], comparator
                )
        # Keep the predeclared high-share adoption decision above, and provide the
        # independently selected lower-share candidate with its own validation receipt.
        early_candidate = bool(
            w > 0
            and m["selection"]["all"] > rc["all"]
            and m["selection"]["late"] > rc["late"]
        )
        if r["release"] or early_candidate:
            for tag, v in test_mix.items():
                write_array(OUT / f"{family}-{tag}.npy", v)
            r["submission" if r["release"] else "secondary_early_submission"] = (
                blend.serialize_submission(
                    OUT / f"{family}-submission.parquet",
                    test_mix["test"],
                    keys,
                    blend.TEMPLATE,
                )
            )
    if (
        solo["random"]["clean_early"]
        > max(solo[k]["clean_early"] for k in ("val", "ordered"))
        and solo["random"]["late"] > solo["val"]["late"]
    ):
        rep["standalone_submission"] = blend.serialize_submission(
            OUT / "random-target-submission.parquet",
            np.load(OUT / "random/test.npy"),
            keys,
            blend.TEMPLATE,
        )
    for dest in (OUT / "results.json", Path(__file__).with_name("results.json")):
        json_out(dest, rep)
    print(rep["standalone"], rep["paired"], flush=True)


if __name__ == "__main__":
    evaluate()
