"""Organizer NDCG and paired buyer bootstrap for the matched source-only FDX experiment."""

import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import polars as pl
from avito_ranker.metrics import ndcg_per_feed
from .. import validation
from ..dec04_stack import scores
from ..dec04_terminal.teacher import normalize
from ..fdx_pilot import blend, verify
from ..fdx_pilot.train import write_array
from .inputs import ARMS, OUT
from .pilot import save_json

WEIGHTS = (0.0, 0.03125, 0.0625, 0.125, 0.25)
FIXED = 0.125
ANCHORS = ("strict_competitors", "historical")
ANCHOR_DIR = OUT.parent / "dec05_gradient/e125"


def split_data():
    val, group, keys = blend.load_split(blend.FLAT, "val", scores.ALIGN["val"])
    labels = verify.validation_frame(
        SimpleNamespace(raw=blend.TEMPLATE.parent, flat=blend.FLAT), val, group, keys
    )
    test, _, test_keys = blend.load_split(blend.FLAT, "test", scores.ALIGN["test"])
    masks = {
        k: v for k, v in blend.wave_masks(val).items() if k in ("all", "early", "late")
    }
    uid = val["user_id"].to_numpy()
    forbidden = np.r_[test["user_id"].to_numpy(), uid[masks["late"]]]
    clean = masks["early"] & ~np.isin(uid, forbidden[forbidden > 0])
    if clean.sum() != 2052:
        raise ValueError("Unexpected independent early tuning cohort")
    return val, group, labels, test, test_keys, masks, clean


def run():
    fit = json.loads((OUT / "train.json").read_text())
    p = Path(fit["protocol"]["parent"])
    val, group, labels, test, test_keys, masks, clean = split_data()
    n = val["M"].to_numpy().astype("i8")
    tn = test["M"].to_numpy().astype("i8")
    target = labels["target"].to_numpy()
    uid, feed = val["user_id"].to_numpy(), val["feed_id"].to_numpy()
    score_org, signature = validation.organizer_scorer(scores.C / "baseline.zip")

    def per(s):
        return ndcg_per_feed(s, target, n.cumsum() - n, n)

    def metric(s, waves):
        local = per(s)
        df = labels.with_columns(pl.Series("score", s))
        result = {
            k: float(score_org(df.filter(masks[k][group]))["ndcg"]) for k in waves
        }
        for k in waves:
            np.testing.assert_allclose(
                local[masks[k]].mean(), result[k], atol=2e-10, rtol=0
            )
        return result, local

    def paired(value, base, k):
        mask = masks[k]
        return blend.pair(value[mask], base[mask], uid[mask], feed[mask])

    val_data = {arm: np.load(OUT / f"{arm}-val.npy") for arm in ARMS}
    val_data["parent"] = np.load(p.with_name(f"{p.stem}-val.npy"))
    own = {k: metric(s, ("all", "early", "late")) for k, s in val_data.items()}
    rep = dict(
        training=fit,
        organizer=signature,
        waves={k: int(v.sum()) for k, v in masks.items()},
        own={k: v[0] for k, v in own.items()},
        paired_trajectory={},
        anchors={},
        tuning=dict(
            clean_early_feeds=int(clean.sum()),
            primary_fixed_share=FIXED,
            early_weights=WEIGHTS,
            residual_weight=0.25,
            release="Clean early picks share; require positive official all and late and positive fixed-share paired trajectory vs matched control on late. Historical results include its broader-source anchor.",
        ),
    )
    for comparator in ("parent", "control", "shuffled"):
        rep["paired_trajectory"][comparator] = {
            k: paired(own["trajectory"][1], own[comparator][1], k)
            for k in ("all", "late")
        }
    test_data = {arm: np.load(OUT / f"{arm}-test.npy") for arm in ARMS}
    rep["raw_submission"] = blend.serialize_submission(
        OUT / "trajectory-submission.parquet",
        test_data["trajectory"],
        test_keys,
        blend.TEMPLATE,
    )
    z = {arm: normalize(val_data[arm], n) for arm in ARMS}
    ztest = {arm: normalize(test_data[arm], tn) for arm in ARMS}
    ns = n[clean]
    rows = clean[group]
    ys = target[rows]
    for fam in ANCHORS:
        a, t, te = [
            normalize(np.load(ANCHOR_DIR / f"{fam}-{tag}.npy"), sizes)
            for tag, sizes in (("oof", n), ("temporal", n), ("test", tn))
        ]
        baseline_a, oa = metric(a, ("all",))
        baseline_t, ot = metric(t, ("early", "late"))
        report = dict(
            anchor_oof=baseline_a, anchor_forward=baseline_t, fixed={}, selected={}
        )
        for arm in ARMS:
            zz = z[arm]
            reg = (1 - FIXED) * a + FIXED * zz
            fut = (1 - FIXED) * t + FIXED * zz
            first, of = metric(reg, ("all",))
            second, tf = metric(fut, ("early", "late"))
            report["fixed"][arm] = dict(
                all=first["all"],
                forward=second,
                vs_anchor_all=paired(of, oa, "all"),
                vs_anchor_late=paired(tf, ot, "late"),
            )
            if arm == "control":
                ca, ct = of, tf
            if arm == "trajectory":
                report["fixed"][arm]["vs_matched_control"] = {
                    k: paired(v, b, k)
                    for k, v, b in [("all", of, ca), ("late", tf, ct)]
                }
            grid = {
                str(w): float(
                    ndcg_per_feed(
                        (1 - w) * t[rows] + w * zz[rows], ys, ns.cumsum() - ns, ns
                    ).mean()
                )
                for w in WEIGHTS
            }
            w = max(WEIGHTS, key=lambda w: grid[str(w)])
            s = (1 - w) * a + w * zz
            f = (1 - w) * t + w * zz
            first, of = metric(s, ("all",))
            second, tf = metric(f, ("early", "late"))
            report["selected"][arm] = dict(
                weight=w,
                clean_early_grid=grid,
                all=first["all"],
                forward=second,
                vs_anchor_all=paired(of, oa, "all"),
                vs_anchor_late=paired(tf, ot, "late"),
            )
            if fam == "strict_competitors" and arm == "trajectory" and w > 0:
                full = (1 - w) * te + w * ztest[arm]
                stem = "experimental-strict-gradient-trajectory-early"
                report["early_selected_experimental"] = {
                    "weight": w,
                    "all": first["all"],
                    "late": second["late"],
                    "submission": blend.serialize_submission(
                        OUT / f"{stem}.parquet", full, test_keys, blend.TEMPLATE
                    ),
                }
                for tag, values in (("oof", s), ("temporal", f), ("test", full)):
                    write_array(OUT / f"{stem}-{tag}.npy", values)
            if (
                arm == "trajectory"
                and w > 0
                and first["all"] > baseline_a["all"]
                and second["late"] > baseline_t["late"]
                and report["fixed"][arm]["vs_matched_control"]["late"]["delta_ndcg"] > 0
            ):
                full = (1 - w) * te + w * ztest[arm]
                report["submission"] = blend.serialize_submission(
                    OUT / f"{fam}-submission.parquet", full, test_keys, blend.TEMPLATE
                )
                for tag, values in (("oof", s), ("temporal", f), ("test", full)):
                    write_array(OUT / f"{fam}-{tag}.npy", values)
        # Isolate the signal the model learned beyond one more optimization pass.
        delta = z["trajectory"] - z["control"]
        fixed_oof, of = metric(a + 0.25 * delta, ("all",))
        fixed_forward, tf = metric(t + 0.25 * delta, ("early", "late"))
        report["fixed_paired_model_difference"] = dict(
            all=fixed_oof["all"],
            forward=fixed_forward,
            vs_anchor_all=paired(of, oa, "all"),
            vs_anchor_late=paired(tf, ot, "late"),
        )
        rep["anchors"][fam] = report
        print(fam, baseline_a, baseline_t, report["selected"]["trajectory"], flush=True)
    save_json(OUT / "results.json", rep)
    save_json(Path(__file__).parent / "results.json", rep)
    print(rep["own"], rep["paired_trajectory"], flush=True)


if __name__ == "__main__":
    run()
