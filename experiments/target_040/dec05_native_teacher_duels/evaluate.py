"""Evaluate and serialize separately the duel ranker and its prespecified 12.5% transfer."""

import json
from pathlib import Path

import numpy as np

from ..dec04_readout.ridge import score, zscore
from ..dec04_stack import scores
from ..dec05_e125_packed.panel import json_out
from ..dec05_native_quant_profile.features import OUT as PROFILE
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_views.evaluate import ANCHOR, SOURCE
from ..dec05_teacher_gate.trees import OUT as TREE
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .duels import METHODS, OUT


def run():
    if (OUT / "results.json").exists():
        return
    val, g, labels, test, keys, masks, clean = split_data()
    ground = labels["target"].to_numpy()
    buyer = val["user_id"].to_numpy()
    feeds = val["feed_id"].to_numpy()
    reference = json.loads((TREE / "results.json").read_text())
    rep = dict(
        fixed_share=0.125,
        fit=json.loads((OUT / "fit.json").read_text()),
        standalone={},
        fixed={},
        paired={},
        submissions={},
    )
    for tag, n in [("val", val["M"].to_numpy()), ("test", test["M"].to_numpy())]:
        raw = {k: np.load(OUT / f"{k}-{tag}.npy") for k in METHODS}
        np.testing.assert_array_equal(
            raw["base"], np.load(PROFILE / f"native-{tag}.npy")
        )
        base = zscore(raw["base"], n)
        student = zscore(zscore(np.load(SOURCE / f"early-{tag}.npy"), n), n)
        previous = zscore(np.load(PROFILE / f"baseline-{tag}.npy"), n)
        stages = ("oof", "temporal") if tag == "val" else ("test",)
        for stage in stages:
            old = 0.875 * zscore(np.load(ANCHOR / f"{stage}.npy"), n) + 0.125 * student
            fixed_base = old + 0.125 * (previous - base)
            pool = {
                k: fixed_base + 0.125 * (zscore(v, n) - base) for k, v in raw.items()
            }
            np.testing.assert_array_equal(fixed_base, pool["base"])
            write_array(OUT / f"fixed-true-{stage}.npy", pool["true"])
            if stage == "test":
                for k, v in [("standalone", raw["true"]), ("fixed", pool["true"])]:
                    name = f"native-duels-{k}.parquet"
                    rep["submissions"][k] = blend.serialize_submission(
                        OUT / name, v, keys, blend.TEMPLATE
                    )
                tmp = OUT / "check-baseline.parquet"
                rep["baseline_sha256"] = blend.serialize_submission(
                    tmp, fixed_base, keys, blend.TEMPLATE
                )["sha256"]
                assert rep["baseline_sha256"] == reference["submission"]["sha256"]
                tmp.unlink()
                continue
            wave = masks["all" if stage == "oof" else "late"]
            scope = (
                {"wave": wave, "clean_early": clean}
                if stage == "oof"
                else {"wave": wave}
            )
            vector = {}
            for arm, variants in [("standalone", raw), ("fixed", pool)]:
                vector[arm] = {}
                for k, v in variants.items():
                    off, sig = scores.official_report(labels, v, val, g, scope)
                    local = score(n, ground, v)
                    for key, ids in scope.items():
                        np.testing.assert_allclose(
                            off[key], local[ids].mean(), rtol=0, atol=2e-10
                        )
                    vector[arm][k] = local[wave]
                    rep[arm].setdefault(stage, {})[k] = off
                    rep["organizer"] = sig
            np.testing.assert_allclose(
                rep["fixed"][stage]["base"]["wave"],
                reference[stage]["fixed"],
                rtol=0,
                atol=2e-10,
            )
            rep["paired"][stage] = {}
            for first, second in [
                ("true", "base"),
                ("true", "mean_probability"),
                ("true", "shuffled"),
                ("mean_probability", "base"),
            ]:
                rep["paired"][stage][first + "_minus_" + second] = {
                    arm: blend.pair(vals[first], vals[second], buyer[wave], feeds[wave])
                    for arm, vals in vector.items()
                }
    for p in (OUT / "results.json", Path(__file__).with_name("results.json")):
        json_out(p, rep)
    print(rep["standalone"], rep["fixed"], rep["submissions"], flush=True)


if __name__ == "__main__":
    run()
