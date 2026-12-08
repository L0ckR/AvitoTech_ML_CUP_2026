"""Transfer the strict buyer-held residual to the independent frozen historical ranking."""

import json
from types import SimpleNamespace
import numpy as np
import polars as pl
from .. import validation
from ..dec04_ensemble.mixer import C, layout
from ..dec04_readout.ridge import bootstrap, score, zscore
from ..dec04_signal.competition import load
from ..fdx_pilot import blend, verify
from .fit import FULL, STRICT, OUT

HALF_STEP = 0.5
VARIANTS = ("joint", "motion_only", "matched_placebo")


def predictions(stage, n):
    suffix = f"{stage}-val" if stage != "test" else stage
    base = np.load(FULL / f"{suffix}.npy")
    original = zscore(np.load(STRICT / f"control-{suffix}.npy"), n)
    target = zscore(base, n)
    out = {"base": base}
    for arm in VARIANTS:
        changed = np.load(OUT / "strict" / f"{arm}-{suffix}.npy")
        out[arm] = target + HALF_STEP * (zscore(changed, n) - original)
    return out


def main():
    output = OUT / "transfer"
    output.mkdir(exist_ok=True)
    f, off, n, g = layout("val")
    user, fi, ts = (f[s].to_numpy() for s in ("user_id", "feed_id", "timestamp"))
    y = load("val", "cand_target")
    keys = np.column_stack((fi[g], load("val", "cand_item_id")))
    labels = verify.validation_frame(
        SimpleNamespace(raw=blend.TEMPLATE.parent, flat=blend.FLAT), f, g, keys
    ).select("feed_id", "target")
    official, sig = validation.organizer_scorer(C / "baseline.zip")
    report = dict(alpha=HALF_STEP, official_sha256=sig, waves={})
    for stage in ("oof", "temporal"):
        pp = predictions(stage, n)
        for name in VARIANTS:
            np.save(output / f"{name}-{stage}-val.npy", pp[name])
        masks = (
            {"all": np.full(len(n), True)}
            if stage == "oof"
            else {
                "early": (ts > validation.FIT_END) & (ts <= validation.TUNE_END),
                "late": ts > validation.TUNE_END,
            }
        )
        for wave, mask in masks.items():
            per = {}
            for k, p in pp.items():
                per[k] = score(n, y, p)[mask]
                verified = official(
                    labels.with_columns(pl.Series("score", p)).filter(mask[g])
                )
                np.testing.assert_allclose(
                    per[k].mean(), verified["ndcg"], atol=1.0e-10, rtol=0.0
                )
            row = dict(ndcg={k: float(v.mean()) for k, v in per.items()}, paired={})
            for a, b in [
                ("joint", "base"),
                ("joint", "matched_placebo"),
                ("motion_only", "base"),
            ]:
                delta = per[a] - per[b]
                row["paired"][f"{a}_vs_{b}"] = dict(
                    delta=float(delta.mean()),
                    ci95=bootstrap(delta, user[mask], fi[mask], 66219),
                )
            report["waves"][wave] = row
            print(wave, row, flush=True)
    ft, _, nt, gt = layout("test")
    scored = predictions("test", nt)["joint"]
    np.save(output / "joint-test.npy", scored)
    keys = np.column_stack((ft["feed_id"].to_numpy()[gt], load("test", "cand_item_id")))
    report["test"] = blend.serialize_submission(
        output / "submission-joint.parquet", scored, keys, blend.TEMPLATE
    )
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["test"], flush=True)


if __name__ == "__main__":
    main()
