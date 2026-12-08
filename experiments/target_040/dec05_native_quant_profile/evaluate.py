"""Measure standalone and fixed-transfer NDCG for actual vs conditionally permuted candidate signatures."""

import json
from pathlib import Path
import numpy as np
from ..dec04_readout.ridge import score, zscore
from ..dec04_stack import scores
from ..dec05_e125_packed.panel import json_out
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_views.evaluate import ANCHOR, SOURCE
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .features import OUT
from .train import OLD, MODES


def run():
    if (OUT / "results.json").exists():
        return
    val, g, labels, test, keys, masks, clean = split_data()
    y = labels["target"].to_numpy()
    user = val["user_id"].to_numpy()
    feed = val["feed_id"].to_numpy()
    rep = dict(
        training=json.loads((OUT / "training.json").read_text()),
        features=json.loads((OUT / "features.json").read_text()),
        fixed_transfer_share=0.125,
        protocol="Training-only exposure + four native teachers frozen as offset, 96 trees on 42429 earlier buyer-disjoint source queries. Placebo permutes all quantization-profile columns within slate, category and embedding availability. Primary pair actual vs placebo.",
        standalone={},
        fixed={},
        paired={},
        submissions={},
    )
    ref = json.loads((OLD / "results.json").read_text())
    for tag, n in [("val", val["M"].to_numpy()), ("test", test["M"].to_numpy())]:
        student = zscore(zscore(np.load(SOURCE / f"early-{tag}.npy"), n), n)
        core = zscore(np.load(OUT / f"native-{tag}.npy"), n)
        raw = {k: np.load(OUT / f"{k}-{tag}.npy") for k in ("baseline", *MODES)}
        for stage in ("oof", "temporal") if tag == "val" else ("test",):
            inc = 0.875 * zscore(np.load(ANCHOR / f"{stage}.npy"), n) + 0.125 * student
            pool = {k: inc + 0.125 * (zscore(v, n) - core) for k, v in raw.items()}
            write_array(OUT / f"fixed-true-{stage}.npy", pool["true"])
            if stage == "test":
                for name, p in [("standalone", raw["true"]), ("fixed", pool["true"])]:
                    rep["submissions"][name] = blend.serialize_submission(
                        OUT / f"native-profile-{name}.parquet", p, keys, blend.TEMPLATE
                    )
                basefile = OLD / "verified/submission.parquet"
                import polars as pl

                reference = pl.read_parquet(basefile)
                sf = reference["score"].to_numpy()
                tpl = pl.DataFrame(
                    {
                        "feed_id": keys[:, 0],
                        "item_id": keys[:, 1],
                        "score": pool["baseline"],
                    }
                )
                from evaluate import write_submission

                # The checked template may have a different row order than the in-memory flat keys.
                tmp = OUT / "baseline-reconstruction.parquet"
                write_submission(tpl, blend.TEMPLATE, tmp)
                np.testing.assert_array_equal(
                    pl.read_parquet(tmp)["score"].to_numpy(), sf
                )
                assert blend.sha256(tmp) == ref["submission"]["sha256"]
                rep["baseline_test_sha256"] = blend.sha256(tmp)
                tmp.unlink()
                continue
            mask = masks["all" if stage == "oof" else "late"]
            stand = {}
            fixed = {}
            scope = (
                {"wave": mask, "clean_early": clean}
                if stage == "oof"
                else {"wave": mask}
            )
            for k, rawpred in [*raw.items(), ("native", core)]:
                fv = inc if k == "native" else pool[k]
                bs = score(n, y, rawpred)
                bf = score(n, y, fv)
                so, sig = scores.official_report(labels, rawpred, val, g, scope)
                fo, _ = scores.official_report(labels, fv, val, g, scope)
                rep["organizer"] = sig
                for name, m in scope.items():
                    np.testing.assert_allclose(
                        [so[name], fo[name]],
                        [bs[m].mean(), bf[m].mean()],
                        rtol=0,
                        atol=2e-10,
                    )
                stand[k] = bs[mask]
                fixed[k] = bf[mask]
                rep["standalone"].setdefault(stage, {})[k] = so
                rep["fixed"].setdefault(stage, {})[k] = fo
            np.testing.assert_allclose(
                [
                    rep["standalone"][stage]["baseline"]["wave"],
                    rep["fixed"][stage]["baseline"]["wave"],
                ],
                [ref[stage]["residual"], ref[stage]["fixed"]],
                rtol=0,
                atol=2e-10,
            )
            obs = rep["paired"][stage] = {}
            u = user[mask]
            f = feed[mask]
            for a, b in [
                ("true", "baseline"),
                ("true", "geometry"),
                ("true", "amplitude"),
                ("true", "shuffled"),
                ("amplitude", "geometry"),
                ("geometry", "baseline"),
            ]:
                obs[a + "_minus_" + b] = dict(
                    standalone=blend.pair(stand[a], stand[b], u, f),
                    fixed=blend.pair(fixed[a], fixed[b], u, f),
                )
    for p in (OUT / "results.json", Path(__file__).with_name("results.json")):
        json_out(p, rep)
    print(rep["standalone"], rep["fixed"], rep["submissions"], flush=True)


if __name__ == "__main__":
    run()
