"""Verify the frozen historical FDX corrections, buyer controls and chronological ranking."""

import json

import numpy as np

from ..dec04_readout import ridge
from ..dec04_stack import scores
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from .fit import ARMS
from .tokens import OUT

HISTORICAL = ridge.HOST / "dec05_gradient/e125"
FIXED = 0.25
WEIGHTS = (0.0, 0.125, 0.25, 0.5, 1.0)


def main():
    v, g, labels, test, keys, masks, clean = split_data()
    n, nt = v["M"].to_numpy(), test["M"].to_numpy()
    u, f = v["user_id"].to_numpy(), v["feed_id"].to_numpy()
    y = labels["target"].to_numpy()
    early_rows = clean[g]
    ns = n[clean]
    a = np.load(ridge.CACHE / "fdx-pilot-all/fdx-val.npy")
    at = np.load(ridge.CACHE / "fdx-pilot-all/fdx-test.npy")
    za = ridge.zscore(a, n)
    zt = ridge.zscore(at, nt)
    base_o, base_f, base_t = [
        np.load(HISTORICAL / f"historical-{role}.npy")
        for role in ("oof", "temporal", "test")
    ]

    def measured(vo, vf):
        oa, sc = scores.official_report(labels, vo, v, g, {"all": masks["all"]})
        fw, _ = scores.official_report(
            labels, vf, v, g, {k: masks[k] for k in ("early", "late")}
        )
        po = ridge.score(n, y, vo)
        pf = ridge.score(n, y, vf)
        np.testing.assert_allclose(
            [po.mean(), pf[masks["early"]].mean(), pf[masks["late"]].mean()],
            [oa["all"], fw["early"], fw["late"]],
            rtol=0,
            atol=2e-10,
        )
        return {**oa, **fw, "clean_early": float(pf[clean].mean())}, (po, pf), sc

    def compared(p, q):
        return {
            k: blend.pair(p[i][masks[k]], q[i][masks[k]], u[masks[k]], f[masks[k]])
            for i, k in enumerate(("all", "late"))
        }

    rb, pb, sc = measured(base_o, base_f)
    rr, pr, _ = measured(a, a)
    np.testing.assert_allclose(
        [rb["all"], rb["late"]],
        [0.3964476498421286, 0.397448142359056],
        rtol=0,
        atol=1.0e-10,
    )
    res = {
        "fit": json.loads((OUT / "fit.json").read_text()),
        "organizer": sc,
        "frozen_fdx": rr,
        "historical": rb,
        "fixed_weight": FIXED,
        "weight_grid": WEIGHTS,
        "early_clean_feeds": int(clean.sum()),
        "arms": {},
        "paired": {},
    }
    pers = {k: {} for k in ("solo", "fixed", "selected")}
    for arm in ARMS:
        vo, vf, te = [
            np.load(OUT / f"{arm}-{k}.npy") for k in ("oof", "temporal", "test")
        ]
        solo, pv, _ = measured(vo, vf)
        do, df = ridge.zscore(vo, n) - za, ridge.zscore(vf, n) - za
        dt = ridge.zscore(te, nt) - zt
        grid = {
            w: float(
                ridge.score(
                    ns, y[early_rows], base_f[early_rows] + w * df[early_rows]
                ).mean()
            )
            for w in WEIGHTS
        }
        w = max(grid, key=grid.get)
        fixed, px, _ = measured(base_o + FIXED * do, base_f + FIXED * df)
        chosen, pc, _ = measured(base_o + w * do, base_f + w * df)
        pers["solo"][arm], pers["fixed"][arm], pers["selected"][arm] = pv, px, pc
        rec = res["arms"][arm] = {
            "standalone": solo,
            "standalone_vs_frozen": compared(pv, pr),
            "fixed_overlay": fixed,
            "fixed_vs_historical": compared(px, pb),
            "grid": grid,
            "selected_weight": w,
            "selected_overlay": chosen,
            "selected_vs_historical": compared(pc, pb),
        }
        if arm in ("random", "domain_contrast"):
            # Keep raw source and early-selected forecasts with keyed Parquet validation.
            rec["standalone_submission"] = blend.serialize_submission(
                OUT / f"submission-fdx-source-{arm}.parquet", te, keys, blend.TEMPLATE
            )
            if w:
                np.save(OUT / f"historical-{arm}-oof.npy", base_o + w * do)
                np.save(OUT / f"historical-{arm}-temporal.npy", base_f + w * df)
                np.save(OUT / f"historical-{arm}-test.npy", base_t + w * dt)
                rec["historical_submission"] = blend.serialize_submission(
                    OUT / f"submission-historical-source-{arm}.parquet",
                    base_t + w * dt,
                    keys,
                    blend.TEMPLATE,
                )
        print(arm, solo, w, chosen, flush=True)
    for typ, arms in pers.items():
        res["paired"][typ] = {
            f"random_minus_{base}": compared(arms["random"], arms[base])
            for base in ("val", "ordered", "shuffled")
        }
        res["paired"][typ]["contrast_minus_random"] = compared(
            arms["domain_contrast"], arms["random"]
        )
    res["random_minus_val_by_length"] = {}
    for wave, index in (("all", 0), ("late", 1)):
        by_length = {}
        for name, length in (("below_50", n < 50), ("at_least_50", n >= 50)):
            m = masks[wave] & length
            ar = pers["solo"]
            by_length[name] = {
                "feeds": int(m.sum()),
                **blend.pair(ar["random"][index][m], ar["val"][index][m], u[m], f[m]),
            }
        res["random_minus_val_by_length"][wave] = by_length
    (OUT / "results.json").write_text(json.dumps(res, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
