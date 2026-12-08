"""Forward transfer the fixed 1/32 random-label calibration to the newer uniform-FDX cohort."""

from pathlib import Path
import numpy as np
from avito_ranker.metrics import ndcg_per_feed
from ..dec04_stack import scores
from ..dec04_terminal.teacher import normalize
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from ..dec05_e125_packed.panel import json_out
from ..dec05_native_trajectory.evaluate import split_data
from .train import OUT

WEIGHT = 1 / 32
ANCHOR = OUT.parent / "dec04_native/panel-density160/covis/comparison"


def main():
    frame, g, lab, test, keys, masks, clean = split_data()
    n = frame["M"].to_numpy().astype("i8")
    tn = test["M"].to_numpy().astype("i8")
    uid, feed = frame["user_id"].to_numpy(), frame["feed_id"].to_numpy()
    a, t, te = [
        normalize(np.load(ANCHOR / f"strict_gradient-{tag}.npy"), lgt)
        for tag, lgt in [("oof", n), ("temporal", n), ("test", tn)]
    ]
    y = lab["target"].to_numpy()
    outdir = OUT / "strict-cohort-transfer"
    outdir.mkdir(exist_ok=True)
    rep = dict(
        weight=WEIGHT,
        anchor=str(ANCHOR / "strict_gradient-{oof,temporal,test}.npy"),
        selection="Weight from previous strict gradient wave frozen at 0.03125 before transfer to strict_cohort.",
        scores={},
        paired={},
        paired_at_fixed_weight={},
    )
    by = {}
    for arm in ("anchor", "val", "ordered", "random"):
        if arm == "anchor":
            oof, forward = a, t
        else:
            src = OUT / arm
            oof = (1 - WEIGHT) * a + WEIGHT * normalize(np.load(src / "oof-val.npy"), n)
            forward = (1 - WEIGHT) * t + WEIGHT * normalize(
                np.load(src / "forward-val.npy"), n
            )
        allscore, sig = scores.official_report(
            lab, oof, frame, g, {"all": masks["all"]}
        )
        fs, _ = scores.official_report(
            lab, forward, frame, g, {k: masks[k] for k in ("early", "late")}
        )
        vo, vt = [ndcg_per_feed(s, y, n.cumsum() - n, n) for s in (oof, forward)]
        by[arm] = (vo, vt)
        np.testing.assert_allclose(
            [vo.mean(), vt[masks["late"]].mean()],
            [allscore["all"], fs["late"]],
            atol=2e-10,
            rtol=0,
        )
        rep["scores"][arm] = dict(
            **allscore, **fs, early_disjoint=float(vt[clean].mean())
        )
        if arm == "random":
            full = (1 - WEIGHT) * te + WEIGHT * normalize(np.load(src / "test.npy"), tn)
            for tag, v in [("oof", oof), ("temporal", forward), ("test", full)]:
                write_array(outdir / f"random-{tag}.npy", v)
            rep["submission"] = blend.serialize_submission(
                outdir / "submission.parquet", full, keys, blend.TEMPLATE
            )
    np.testing.assert_allclose(
        [rep["scores"]["anchor"][k] for k in ("all", "late")],
        [0.38595891473824556, 0.3877965496463071],
        atol=2e-9,
        rtol=0,
    )
    for k, i in [("all", 0), ("late", 1)]:
        m = masks[k]
        rep["paired"][k] = blend.pair(
            by["random"][i][m], by["anchor"][i][m], uid[m], feed[m]
        )
    for arm in ("val", "ordered"):
        rep["paired_at_fixed_weight"][arm] = {
            k: blend.pair(
                by["random"][i][masks[k]],
                by[arm][i][masks[k]],
                uid[masks[k]],
                feed[masks[k]],
            )
            for k, i in [("all", 0), ("late", 1)]
        }
    rep["organizer"] = sig
    for dest in (outdir / "results.json", Path(__file__).with_name("cohort.json")):
        json_out(dest, rep)
    print(rep, flush=True)


if __name__ == "__main__":
    main()
