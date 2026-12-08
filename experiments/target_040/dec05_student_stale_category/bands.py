"""Exploratory decomposition after the registered A5 contrast, without fitting another weight."""

import argparse
from pathlib import Path
import numpy as np
from ..dec04_readout.ridge import score, zscore
from ..dec04_stack import scores
from ..dec05_e125_packed.panel import json_out
from ..dec05_native_quant_profile.features import OUT as PROFILE
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_expand.checkpoint import STUDENT
from ..dec05_student_views.evaluate import ANCHOR
from ..fdx_pilot import blend
from .evaluate import nearest, logmass
from .infer import OUT, TREATMENTS


def run(s):
    file = OUT / f"{s}-depths.json"
    if file.exists():
        return
    v, g, lab, t, keys, waves, early = split_data()
    table = v if s == "val" else t
    n, group, cat, cell, depth = nearest(s, table)
    stored = np.load(STUDENT / f"source-{s}.npy")
    base = zscore(stored, n)
    lm = {
        k: logmass(np.load(OUT / f"{k}-{s}.npy"), n, group, cell) for k, _ in TREATMENTS
    }
    residual = zscore(np.load(PROFILE / f"baseline-{s}.npy"), n) - zscore(
        np.load(PROFILE / f"native-{s}.npy"), n
    )
    stages = ("oof", "temporal") if s == "val" else ("test",)
    anchors = {
        m: 0.875 * zscore(np.load(ANCHOR / f"{m}.npy"), n)
        + 0.125 * zscore(base, n)
        + 0.125 * residual
        for m in stages
    }
    rep = dict(
        scope="post-primary fixed depth decomposition, no parameter selection",
        outcomes={},
    )
    y = lab["target"].to_numpy()
    for arm, eligible, k in (
        ("8_to_31", (depth >= 8) & (depth < 32), 8),
        ("32_plus", (depth >= 32) & (depth < 256), 32),
        ("8_plus", (depth >= 8) & (depth < 256), 8),
    ):
        if s == "test" and arm != "8_to_31":
            continue
        output = dict(raw=stored)
        for intervention in ("skip", "trim"):
            change = 0.5 * (lm[intervention + str(k)] - lm["raw"])
            output[intervention] = (
                stored.astype("f8") + np.where(eligible, change, 0.0)
            ).astype("f4")
        local = rep["outcomes"][arm] = {}
        for m, anc in anchors.items():
            fixed = {
                key: anc + 0.125 * (zscore(pred, n) - base)
                for key, pred in output.items()
            }
            if s == "test":
                rep["exploratory_file"] = blend.serialize_submission(
                    OUT / "stale-category-depth8-to31-only.parquet",
                    fixed["skip"],
                    keys,
                    blend.TEMPLATE,
                )
                continue
            mask = waves["all" if m == "oof" else "late"]
            observations = (
                {"wave": mask, "clean_early": early} if m == "oof" else {"wave": mask}
            )
            users = table["user_id"].to_numpy()[mask]
            feeds = table["feed_id"].to_numpy()[mask]
            for name, vars in (("standalone", output), ("fixed", fixed)):
                metrics = {}
                a = local.setdefault(m, {})[name] = {}
                for key, arr in vars.items():
                    means, _ = scores.official_report(lab, arr, v, g, observations)
                    metrics[key] = score(n, y, arr)[mask]
                    np.testing.assert_allclose(
                        means["wave"], metrics[key].mean(), atol=2e-10, rtol=0
                    )
                    a[key] = means
                for other in ("trim", "raw"):
                    a["skip_minus_" + other] = blend.pair(
                        metrics["skip"], metrics[other], users, feeds
                    )
    for path in (file, Path(__file__).with_name(file.name)):
        json_out(path, rep)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("val", "test"))
    run(p.parse_args().split)
