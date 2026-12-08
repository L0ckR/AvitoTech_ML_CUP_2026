"""Re-run the published prior readout optimizer, including catalog features inside each outer split."""

import json
import numpy as np
import polars as pl
from experiments.target_040 import validation
from experiments.target_040.dec04_ensemble.mixer import layout
from experiments.target_040.dec04_signal.fit import fit as listwise_fit
from experiments.target_040.dec04_readout.ridge import CACHE, FLAT, bootstrap, score
from .catalog import OUT
from .nested import make

DEST = OUT / "nested-original-fdx"


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    f, n, a, x, sets = make("val", "fdx-priors")
    tf, _, _, _ = layout("test")
    y = np.load(FLAT / "val/cand_target.npy")
    g = np.repeat(np.arange(len(n)), n)
    t = f["timestamp"].to_numpy()
    u = f["user_id"].to_numpy()
    fi = f["feed_id"].to_numpy()
    ft = t <= validation.FIT_END
    early = (t > validation.FIT_END) & (t <= validation.TUNE_END)
    late = t > validation.TUNE_END
    tu = tf["user_id"].to_numpy()
    banned = np.r_[tu, u[~ft]]
    timefit = ft & ~np.isin(u, banned[banned > 0])
    gid = np.where(u > 0, u, -1 - fi.astype("i8"))
    un, inv = np.unique(gid, return_inverse=True)
    fold = (np.random.default_rng(20261205).permutation(len(un)) % 5)[inv]
    result = {}
    for arm in ("priors", "joint"):
        c = sets[arm]
        xx = x[:, c]
        oof = np.empty_like(a)
        forward = a.copy()
        history = []
        weights = []
        for k in range(-1, 5):
            fitmask = timefit if k < 0 else timefit & (fold != k)
            tune = early if k < 0 else early & (fold != k)
            if k >= 0:
                assert not np.intersect1d(gid[fitmask | tune], gid[fold == k]).size
            co = listwise_fit(xx, a, y, n, fitmask)
            er = tune[g]
            base = a[er]
            delta = xx[er] @ co
            grid = {
                alpha: float(score(n[tune], y[er], base + alpha * delta).mean())
                for alpha in (0.0, 0.25, 0.5, 1.0, 2.0)
            }
            alpha = max(grid, key=grid.get)
            w = (co * alpha).astype("f4")
            if k < 0:
                rr = (~ft)[g]
                forward[rr] = a[rr] + xx[rr] @ w
            else:
                rr = (fold == k)[g]
                oof[rr] = a[rr] + xx[rr] @ w
                weights.append(w)
            history.append(
                dict(
                    fold=k,
                    fit=int(fitmask.sum()),
                    tune=int(tune.sum()),
                    alpha=alpha,
                    grid=grid,
                )
            )
        result[arm] = {
            "oof": oof,
            "temporal": forward,
            "history": history,
            "weights": weights,
        }
        print(arm, "fit complete", flush=True)
    del x, xx
    _, nn, at, tx, testsets = make("test", "fdx-priors")
    official, sig = validation.organizer_scorer(CACHE / "baseline.zip")
    report = {
        "optimizer": "existing dec04_signal.fit.fit L-BFGS, fixed ridge 0.006; source-only FDX; fit period only for every outer training; alpha selected excluding outer buyers",
        "organizer_sha256": sig,
        "arms": {},
    }
    for arm, r in result.items():
        rec = {"folds": r["history"]}
        pred = (at + tx[:, testsets[arm]] @ np.mean(r["weights"], axis=0)).astype("f4")
        assert np.isfinite(pred).all()
        np.save(DEST / f"{arm}-test.npy", pred)
        for mode in ("oof", "temporal"):
            zz = r[mode]
            np.save(DEST / f"{arm}-{mode}-val.npy", zz)
            per = score(n, y, zz)
            base = score(n, y, result["priors"][mode])
            windows = {"early": early, "late": late}
            if mode == "oof":
                windows["all"] = np.ones_like(ft)
            for tag, m in windows.items():
                rr = m[g]
                a1 = official(
                    pl.DataFrame(
                        {"feed_id": fi[g[rr]], "target": y[rr], "score": zz[rr]}
                    )
                )["ndcg"]
                np.testing.assert_allclose(a1, per[m].mean(), rtol=0.0, atol=1.0e-10)
                dv = (per - base)[m]
                rec[mode + "-" + tag] = dict(
                    ndcg=a1,
                    delta_vs_priors=float(dv.mean()),
                    ci95=bootstrap(dv, u[m], fi[m], 20261204),
                )
        report["arms"][arm] = rec
        print(arm, rec["temporal-late"], rec["oof-all"], flush=True)
    (DEST / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
