"""Chronologically freeze dosage and compare the same source interventions above Public and r02."""

import numpy as np
import polars as pl

from experiments.target_039.learner.fit import FIT_END, TUNE_END

from ....sequential_transducer.context_readout.fit import make_baseline
from ....target_guided_updates.evaluate import (
    assess,
    compare,
    components,
    official_scorer,
)
from ...reweighted.evaluate import DOSE, pure_r02
from ...reweighted.fit import VAL
from .data import WORK, write


def transfer(data, b, fit, raw):
    f, i, y, t = (data[k] for k in "fiyt")
    st, n = components(f)
    cal = data["prior"]
    waves = {"early": (t > FIT_END) & (t <= TUNE_END), "late": t > TUNE_END}
    assert [int(k[st].sum()) for k in [fit, cal, *waves.values()]] == [
        5006,
        2524,
        2069,
        4811,
    ]

    def centered(v):
        return v - np.repeat(np.add.reduceat(v, st) / n, n)

    bc = centered(b.astype("f8"))
    wt = 1.0 / (np.repeat(n, n)[fit] * 5006)
    variance = wt @ bc[fit] ** 2
    A, B, C, D = raw.T
    src = {
        "real_minus_ordinary": A - D,
        "sham_minus_ordinary": B - D,
        "real_minus_sham": A - B,
        "real_minus_witness": A - C,
        "witness_minus_ordinary": C - D,
        "real_absolute": A,
        "ordinary_absolute": D,
    }
    resid = {}
    info = {}
    for name, v in src.items():
        v = centered(v)
        s = (wt * bc[fit]) @ v[fit] / variance
        z = v - s * bc
        resid[name] = z
        info[name] = {
            "slope": float(s),
            "rms_conditional": float(np.sqrt(wt @ z[fit] ** 2)),
        }
    scale = float(np.sqrt(variance) / info["real_minus_ordinary"]["rms_conditional"])

    def checked(mask, z, a, judge=False):
        scores = (b[mask].astype("f8") + a * z[mask]).astype("f4") if a else b[mask]
        return assess(
            scores, f[mask], i[mask], y[mask], official_scorer() if judge else None
        )

    refs = {k: checked(mask, bc, 0, True) for k, mask in [("cal", cal), *waves.items()]}
    grid = [
        float(
            (
                checked(cal, resid["real_minus_ordinary"], a * scale)["ndcg"]
                - refs["cal"]["ndcg"]
            ).mean()
        )
        for a in DOSE
    ]
    a = DOSE[int(np.argmax(grid))]
    ret = {
        "early_projection": info,
        "fixed_alpha": a,
        "scale": scale,
        "cal_grid_deltas": grid,
        "base_ndcg": {k: float(r["ndcg"].mean()) for k, r in refs.items()},
        "waves": {},
    }
    for name, mask in waves.items():
        out = {}
        ref = refs[name]
        for dose, val in [
            ("selected", a * scale),
            ("fixed_1_8", 0.125 * scale),
            ("source_native", 1.0),
        ]:
            metrics = {}
            for tag, z in resid.items():
                if tag.endswith("_absolute") and dose != "source_native":
                    continue
                m = checked(
                    mask, z, val, dose == "selected" and tag == "real_minus_ordinary"
                )
                metrics[tag] = compare(m, ref, y[mask])
                if tag == "real_minus_ordinary":
                    delta = m["ndcg"] - ref["ndcg"]
                    metrics[tag]["label_oracle_choose_intervention_or_base"] = float(
                        np.maximum(delta, 0.0).mean()
                    )
            out[dose] = metrics
        ret["waves"][name] = out
    return ret


def run():
    data, b, fit, _ = make_baseline()
    keys = pl.read_parquet(VAL / "val-keys.parquet")
    for k, g in [("feed_id", "f"), ("item_id", "i")]:
        np.testing.assert_array_equal(keys[k].to_numpy(), data[g])
    first = pure_r02(*(data[k] for k in "fity"))
    reports = {}
    for group in ["all", "different", "strict", "geometric"]:
        raw = np.load(WORK / f"{group}-val-delta.npy")
        assert raw.shape == (len(b), 4) and np.isfinite(raw).all()
        reports[group] = {}
        for base_name, base in [("public", b), ("r02", first)]:
            r = transfer(data, base, fit, raw)
            reports[group][base_name] = r
            print(
                group,
                base_name,
                r["fixed_alpha"],
                [
                    r["waves"][k]["selected"]["real_minus_ordinary"]["delta"]
                    for k in ["early", "late"]
                ],
                flush=True,
            )
    write("evaluation", reports)


if __name__ == "__main__":
    run()
