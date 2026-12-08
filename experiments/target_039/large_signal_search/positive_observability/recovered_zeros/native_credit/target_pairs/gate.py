"""Secondary predeclared source-opponent classifier on the identical target dyads."""

import json

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit, logit

from ..fit import VAL_REPS
from ..mixed_opponents.fit import gates
from .run import (
    BANK,
    FIT_END,
    HERE,
    THRESHOLDS,
    TUNE_END,
    WORK,
    assess,
    components,
    make_baseline,
    official_scorer,
)


def main():
    d, b, old, _ = make_baseline()
    f, i, y, t = (d[k] for k in "fiyt")
    st, n = components(f)
    q = np.load(WORK / "validation.npz")
    g, l, h, r1, r2 = q["pairs"].T
    d0 = np.load(BANK / "transfer.npz")["full_val_delta"]
    k = pl.read_parquet(VAL_REPS / "seed42-keys.parquet")
    order = np.lexsort((k["item_id"], k["feed_id"]))
    np.testing.assert_array_equal(k["item_id"].to_numpy()[order], i)
    np.testing.assert_array_equal(k["feed_id"].to_numpy()[order], f)
    hs = np.load(VAL_REPS / "seed42-hidden.npy", mmap_mode="r")
    w = np.load(BANK / "mixed-opponents.npz")
    prob = np.zeros((len(g), 2), "f4")
    for a in range(0, len(g), 8192):
        sl = slice(a, a + 8192)
        v1 = ((hs[order[l[sl]]] - w["mu"]) / w["sd"]).clip(-5, 5)
        v2 = ((hs[order[h[sl]]] - w["mu"]) / w["sd"]).clip(-5, 5)
        prob[sl] = gates(v1, v2, w["gate"][:, :2])
    dz = d0[h, 0] - d0[l, 0]
    xb = b[l] - b[h]
    oldlog = logit(q["real"].clip(1e-7, 1 - 1e-7))
    target = y[h].astype("i4") - y[l]
    disc = 1 / np.log2(np.arange(max(n)) + 2)
    size = np.add.reduceat(y, st).astype("i4")
    gain = (disc[r1] - disc[r2]) / np.r_[0.0, disc.cumsum()][size[g]]
    use = old[l] & (target != 0)
    obs = (target[use] > 0).astype("f8")
    wt = gain[use]
    wt = wt / wt.sum()
    result = {}
    persist = {}
    groups = {
        "cal": d["prior"],
        "early": (t > FIT_END) & (t <= TUNE_END),
        "late": t > TUNE_END,
    }
    for arm, j in [("gate", 0), ("sham_gate", 1)]:
        u = prob[:, j].astype("f8")
        x = np.column_stack(
            [u, u * dz, u * xb, u * np.log1p(r1), u * np.log1p(r2 - r1), u * oldlog]
        )
        m = wt @ x[use]
        sd = np.sqrt(wt @ (x[use] - m) ** 2).clip(0.04)
        x = ((x - m) / sd).clip(-6, 6)
        xx = x[use]
        off = oldlog[use]

        def cost(w, xx=xx, off=off):
            s = off + xx @ w
            return wt @ (np.logaddexp(0.0, s) - s * obs) + 0.075 * 0.5 * (
                w @ w
            ), xx.T @ (wt * (expit(s) - obs)) + 0.075 * w

        res = minimize(
            cost,
            np.zeros(x.shape[1]),
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-14, "gtol": 1e-9},
        )
        assert res.success
        pp = expit(oldlog + x @ res.x)
        persist.update({arm + "_w": res.x, arm + "_mean": m, arm + "_sd": sd})

        def measure(mask, th, pp=pp):
            sel = mask[l] & (pp >= th)
            change = (target[sel] * gain[sel]).sum() / mask[st].sum()
            return float(change), sel

        curve = [measure(groups["cal"], v)[0] for v in THRESHOLDS]
        th = THRESHOLDS[int(np.argmax(curve))]
        persist[arm + "_threshold"] = th
        result[arm] = {"threshold": th, "curve": curve, "waves": {}}
        for wave, mask in groups.items():
            val, sel = measure(mask, th)
            sc = b.copy()
            sc[l[sel]], sc[h[sel]] = b[h[sel]], b[l[sel]]
            ref = assess(b[mask], f[mask], i[mask], y[mask])
            ev = assess(sc[mask], f[mask], i[mask], y[mask], official_scorer())
            np.testing.assert_allclose(
                val, np.mean(ev["ndcg"] - ref["ndcg"]), atol=1e-14
            )
            result[arm]["waves"][wave] = {
                "delta": val,
                "selected": int(sel.sum()),
                "helped": int((target[sel] > 0).sum()),
                "hurt": int((target[sel] < 0).sum()),
                "top1_helped": int(np.sum(sel & (r1 == 0) & (target > 0))),
                "top1_hurt": int(np.sum(sel & (r1 == 0) & (target < 0))),
            }
    np.savez(HERE / "gate-weights.npz", **persist)
    (HERE / "gate-results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
