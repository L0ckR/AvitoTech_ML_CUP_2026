"""Rebuild the archived bounded stochastic ensemble and add the frozen A5 category-mass shift."""

import gc
import json
from pathlib import Path
import lightgbm as lgb
import numpy as np
from ..dec04_readout.ridge import score, zscore
from ..dec04_stack import scores
from ..dec05_e125_packed.panel import json_out
from ..dec05_history_choice.evaluate import teacher_members
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_expand.checkpoint import STUDENT
from ..dec05_student_views.evaluate import ANCHOR, SOURCE, OUT as VIEWS
from ..dec05_teacher_gate.trees import matrix, OUT as TREE
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .evaluate import masks_for_validation, nearest
from .infer import OUT

PARENT = VIEWS / "stochastic-bounded"


def run():
    output = OUT / "stochastic.json"
    if output.exists():
        return
    primary = json.loads((OUT / "results.json").read_text())
    certified = json.loads((PARENT / "results.json").read_text())
    assert certified["draws"] == 8 and certified["share"] == 0.125
    parent_file = PARENT / "submission.parquet"
    assert blend.sha256(parent_file) == certified["submission"]["sha256"]
    v, g, lab, t, keys, waves, _ = split_data()
    ground = lab["target"].to_numpy()
    user = v["user_id"].to_numpy()
    feed = v["feed_id"].to_numpy()
    rep = dict(
        weight=0.125,
        original_A5_test_sha256=primary["submission"]["fixed"]["sha256"],
        parent_source_sha256=blend.sha256(PARENT / "results.json"),
        parent_test_sha256=blend.sha256(parent_file),
        transfer="original stochastic-bounded + .125*(z(A5 with half category log-mass shift)-z(original A5))",
        standalone_A5=primary["standalone"],
        scope=primary["inference"]["common_roster_sha"],
        metrics={},
        paired={},
        hashes={},
        group_counts={},
    )
    tr = lgb.Booster(model_file=str(TREE / "residual.lgb"))
    for s, tab in (("val", v), ("test", t)):
        x, n, native, fields, rows = matrix(s, tab, teacher_members(s))
        np.testing.assert_array_equal(rows, np.arange(len(rows)))
        assert tr.feature_name() == fields
        residual = zscore(
            native + tr.predict(x, num_threads=2).astype("f4"), n
        ) - zscore(native, n)
        del x, rows
        gc.collect()
        eg_path = SOURCE / f"early-{s}.npy"
        sm = PARENT / f"log_mean_probability-{s}.npy"
        det = PARENT / f"deterministic-{s}.npy"
        a5 = STUDENT / f"source-{s}.npy"
        sh = OUT / f"student-skip-{s}.npy"
        ct = OUT / f"student-trim-{s}.npy"
        rep["hashes"][s] = {
            p.name: blend.sha256(p) for p in (sm, det, eg_path, a5, sh, ct)
        }
        early = zscore(zscore(np.load(eg_path), n), n)
        stochastic = zscore(np.load(sm), n) - zscore(np.load(det), n)
        origin = zscore(np.load(a5), n)
        transfer = {
            k: 0.125 * (zscore(np.load(p), n) - origin)
            for k, p in (("skip", sh), ("trim", ct))
        }
        if s == "val":
            _, _, _, _, dep = nearest("val", v)
            bins = masks_for_validation(v, ground, n, dep)
        for stage in ("oof", "temporal") if s == "val" else ("test",):
            inc = (
                0.875 * zscore(np.load(ANCHOR / f"{stage}.npy"), n)
                + 0.125 * early
                + 0.125 * residual
            )
            base = inc + 0.125 * stochastic
            arrs = {"raw": base, **{k: base + d for k, d in transfer.items()}}
            write_array(OUT / f"stochastic-skip-{stage}.npy", arrs["skip"])
            if s == "test":
                assert len(n) == 28595 and len(base) == 2904806
                tmp = OUT / "stochastic-replay-check.parquet"
                old = blend.serialize_submission(tmp, base, keys, blend.TEMPLATE)
                assert old["sha256"] == rep["parent_test_sha256"]
                tmp.unlink()
                rep["test_feeds"] = len(n)
                rep["submission"] = blend.serialize_submission(
                    OUT / "stale-category-stochastic.parquet",
                    arrs["skip"],
                    keys,
                    blend.TEMPLATE,
                )
                rep["test_changes"] = blend.test_changes(
                    arrs["skip"], base, np.repeat(np.arange(len(n)), n), n, keys[:, 1]
                )
                continue
            wave = waves["all" if stage == "oof" else "late"]
            masks = {
                "wave": wave,
                "pure_8_31": wave & bins["pure_8_31"],
                "pure_32plus": wave & bins["pure_32plus"],
            }
            rep["group_counts"][stage] = {k: int(m.sum()) for k, m in masks.items()}
            local = {}
            pv = {}
            for k, raw in arrs.items():
                obs, sig = scores.official_report(lab, raw, v, g, masks)
                pv[k] = score(n, ground, raw)
                for name, ids in masks.items():
                    np.testing.assert_allclose(
                        obs[name], pv[k][ids].mean(), atol=2e-10, rtol=0
                    )
                local[k] = obs
            rep["metrics"][stage] = local
            rep["organizer"] = sig
            np.testing.assert_allclose(
                certified[stage]["fixed"], local["raw"]["wave"], atol=2e-10, rtol=0
            )
            rep["paired"][stage] = {
                a + "_minus_" + b: {
                    k: blend.pair(pv[a][m], pv[b][m], user[m], feed[m])
                    for k, m in masks.items()
                }
                for a, b in (("skip", "trim"), ("skip", "raw"))
            }
    for path in (output, Path(__file__).with_name("stochastic.json")):
        json_out(path, rep)
    print(rep["metrics"], rep["submission"], flush=True)


if __name__ == "__main__":
    run()
