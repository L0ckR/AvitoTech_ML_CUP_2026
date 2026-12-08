"""Secondary control matching the realized local and placebo step sizes within each unlabelled slate."""

from pathlib import Path
import numpy as np
from ..dec04_readout.ridge import score, zscore
from ..dec04_stack import scores
from ..dec05_e125_packed.panel import json_out
from ..dec05_native_quant_profile.features import OUT as PROFILE
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_views.evaluate import ANCHOR, SOURCE, OUT as VIEWS
from ..fdx_pilot import blend
from .bank import OUT

LIMIT = 0.10


def match(base, arrs, n):
    off = n.cumsum() - n
    g = np.repeat(np.arange(len(n)), n)
    b = base.astype("f8")
    p = np.exp(b - np.maximum.reduceat(b, off)[g])
    p /= np.add.reduceat(p, off)[g]
    centered = {}
    norm = {}
    for k, raw in arrs.items():
        d = raw.astype("f8") - b
        d -= np.add.reduceat(p * d, off)[g]
        centered[k] = d
        norm[k] = np.sqrt(np.add.reduceat(p * d * d, off))
    t = np.minimum(LIMIT, np.minimum(norm["local"], norm["shuffled"]))
    out = {}
    for key, x in centered.items():
        d = x * (t / np.maximum(norm[key], 1.0e-12))[g]
        np.testing.assert_allclose(
            np.sqrt(np.add.reduceat(p * d * d, off)), t, rtol=0, atol=1.0e-10
        )
        out[key] = (b + d).astype("f4")
    receipt = {
        k: dict(
            median=float(np.median(v)),
            mean=float(v.mean()),
            q90=float(np.quantile(v, 0.9)),
        )
        for k, v in {**norm, "matched": t}.items()
    }
    return out, receipt


def run():
    path = OUT / "amplitude.json"
    if path.exists():
        return
    rep = dict(
        scope="post-primary fixed per-query scale control under the frozen teacher distribution",
        cap=LIMIT,
        anchor_share=0.125,
        steps={},
        results={},
    )
    v, g, labels, t, keys, ws, _ = split_data()
    y = labels["target"].to_numpy()
    user = v["user_id"].to_numpy()
    feed = v["feed_id"].to_numpy()
    sd = VIEWS / "stochastic-bounded"
    for s, tab in (("val", v), ("test", t)):
        n = tab["M"].to_numpy()
        base = np.load(OUT / f"{s}-base.npy")
        z = zscore(base, n)
        residual = zscore(np.load(PROFILE / f"baseline-{s}.npy"), n) - zscore(
            np.load(PROFILE / f"native-{s}.npy"), n
        )
        early = zscore(zscore(np.load(SOURCE / f"early-{s}.npy"), n), n)
        drop = zscore(np.load(sd / f"log_mean_probability-{s}.npy"), n) - zscore(
            np.load(sd / f"deterministic-{s}.npy"), n
        )
        for stage in ("oof", "temporal") if s == "val" else ("test",):
            sc = {
                k: np.load(OUT / f"{stage}-{k}-{s}.npy") for k in ("local", "shuffled")
            }
            pred, rr = match(base, sc, n)
            rep["steps"][stage] = rr
            pred["raw"] = base
            anchor = (
                0.875 * zscore(np.load(ANCHOR / f"{stage}.npy"), n)
                + 0.125 * early
                + 0.125 * residual
                + 0.125 * drop
            )
            fixed = {
                k: anchor + 0.125 * (zscore(arr, n) - z) for k, arr in pred.items()
            }
            if s == "test":
                rep["test_submission"] = blend.serialize_submission(
                    OUT / "neighbor-gradient-amplitude-fixed.parquet",
                    fixed["local"],
                    keys,
                    blend.TEMPLATE,
                )
                continue
            m = ws["all" if stage == "oof" else "late"]
            for name, vals in (("standalone", pred), ("fixed", fixed)):
                r = rep["results"].setdefault(stage, {})[name] = {}
                per = {}
                for k, arr in vals.items():
                    means, sig = scores.official_report(labels, arr, v, g, {"wave": m})
                    per[k] = score(n, y, arr)[m]
                    np.testing.assert_allclose(
                        means["wave"], per[k].mean(), rtol=0, atol=2e-10
                    )
                    r[k] = means["wave"]
                    rep["organizer"] = sig
                for other in ("raw", "shuffled"):
                    r["local_minus_" + other] = blend.pair(
                        per["local"], per[other], user[m], feed[m]
                    )
    for p in (path, Path(__file__).with_name(path.name)):
        json_out(p, rep)


if __name__ == "__main__":
    run()
