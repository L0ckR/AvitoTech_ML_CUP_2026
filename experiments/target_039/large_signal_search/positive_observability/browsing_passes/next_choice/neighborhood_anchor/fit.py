"""Matched listwise training for exact nearest recipients and two controls on old randomized feeds."""

import numpy as np
import polars as pl
from scipy.optimize import minimize

from ....recovered_zeros.native_credit.fit import VAL_REPS
from ....reweighted.fit import VAL
from .stage import ARCHIVE, HERE, SRC, WORK, save


def targets(d, g):
    off = d["off"]
    sz = np.diff(off)
    n = len(sz)
    who = np.repeat(np.arange(n), sz)
    nb = g["neighbor"]
    y = d["y"].astype("f8")
    sup = (nb >= 0) & (y > 0)
    true = np.bincount(nb[sup], minlength=len(y)).astype("f8")
    ordinary = np.where(sup, y, 0.0)
    sham = np.empty_like(true)
    sham[g["shuff"]] = true
    count = np.add.reduceat(true, off[:-1])
    np.testing.assert_array_equal(count, np.add.reduceat(ordinary, off[:-1]))
    np.testing.assert_array_equal(count, np.add.reduceat(sham, off[:-1]))
    assert np.array_equal(np.sort(g["shuff"]), np.arange(len(y))) and np.all(
        who == who[g["shuff"]]
    )
    assert np.all(g["cat"] == g["cat"][g["shuff"]])
    return {"surrogate": true, "ordinary": ordinary, "sham": sham}, count


def main():
    d = dict(np.load(ARCHIVE))
    g = dict(np.load(WORK / "graph.npz"))
    off = d["off"]
    sz = np.diff(off)
    st = off[:-1]
    f, i, b, y = (d[k] for k in "fiby")
    old = np.load(SRC / "val.npz")
    key = pl.read_parquet(VAL_REPS / "seed42-keys.parquet")
    ix = np.lexsort((key["item_id"].to_numpy(), key["feed_id"].to_numpy()))
    np.testing.assert_array_equal(key["feed_id"].to_numpy()[ix], f)
    np.testing.assert_array_equal(key["item_id"].to_numpy()[ix], i)
    keys = pl.read_parquet(VAL / "val-keys.parquet")
    np.testing.assert_array_equal(keys["feed_id"], f)
    np.testing.assert_array_equal(keys["item_id"], i)
    teacher = np.load(VAL_REPS / "seed42-hidden.npy", mmap_mode="r")
    choice = np.load(VAL / "val-X.npy", mmap_mode="r")
    p = g["prob"]
    mass = g["incoming"]
    nb = g["neighbor"]
    total = np.add.reduceat(mass, st)
    keep = ~(nb >= 0)
    source_mass = np.repeat(total, sz)
    cbase = np.repeat(np.add.reduceat(b.astype("f8"), st) / sz, sz)
    base_extra = np.column_stack(
        [b - cbase, np.log(p), np.log(np.repeat(sz, sz)), (b - cbase) ** 2]
    ).astype("f4")

    def features(r):
        return np.column_stack([teacher[ix[r]], choice[r], g["stat"][r], base_extra[r]])

    t, count = targets(d, g)
    eligible = count > 0
    fit = d["fit"] & eligible
    rows = np.flatnonzero(np.repeat(fit, sz))
    ex = features(rows).astype("f8")
    nfit = int(fit.sum())
    size = sz[fit]
    starts = np.r_[0, size.cumsum()][:-1]
    wt = 1 / np.repeat(nfit * size, size)
    mu = wt @ ex
    sd = np.sqrt(wt @ (ex - mu) ** 2).clip(0.035)
    x = ((ex - mu) / sd).clip(-6, 6)
    base = b[rows].astype("f8")
    ex = None
    prior = {"unit": p, "propagate_keep": mass + p * keep}
    cond = np.divide(mass, source_mass, out=p.copy(), where=source_mass > 0)
    prior["propagate_conditional"] = cond
    training = {}
    weights = {}
    for name, yy in t.items():
        labels = yy[rows] / np.repeat(count[fit], size)
        emp = x.T @ labels / nfit

        def loss(w, emp=emp, labels=labels):
            v = base + x @ w
            high = np.maximum.reduceat(v, starts)
            v0 = v - np.repeat(high, size)
            e = np.exp(v0)
            den = np.add.reduceat(e, starts)
            pp = e / np.repeat(den, size)
            loss = (high + np.log(den)).mean() - (labels @ v) / nfit + 0.025 * (w @ w)
            grad = x.T @ pp / nfit - emp + 0.05 * w
            return loss, grad

        res = minimize(
            loss,
            np.zeros(x.shape[1]),
            method="L-BFGS-B",
            jac=True,
            options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 250},
        )
        assert res.success and abs(res.jac).max() < 2e-6
        v = b.astype("f8").copy()
        for a in range(0, len(b), 16384):
            loc = slice(a, a + 16384)
            v[loc] += ((features(loc) - mu) / sd).clip(-6, 6) @ res.x
        e = np.exp(v - np.repeat(np.maximum.reduceat(v, st), sz))
        model = e / np.repeat(np.add.reduceat(e, st), sz)
        prior[name] = source_mass * model + p * keep
        weights[name] = res.x
        training[name] = {
            "steps": res.nit,
            "loss": res.fun,
            "gradient_inf": abs(res.jac).max(),
        }
    for key, v in prior.items():
        prior[key] = (0.98 * v + 0.02 * p).astype("f8")
        np.testing.assert_allclose(
            np.add.reduceat(prior[key], st), np.ones(len(sz)), rtol=0, atol=5e-14
        )
    np.savez(HERE / "weights.npz", mean=mu, sd=sd, **weights)
    np.savez(WORK / "priors.npz", **prior)
    report = {"training": training, "splits": {}}
    for wave in ["fit", "cal", "early", "late"]:
        mask = d[wave]
        r = np.repeat(mask, sz)
        sup = mask & eligible
        test = mask & old["valid"]
        gold = old["seed"][test]
        tgt = nb[gold]
        supported = tgt >= 0
        cov = {
            "feeds": int(mask.sum()),
            "feeds_any_graph": int((mask & (total > 0)).sum()),
            "feeds_supported_positive": int(sup.sum()),
            "all_positives": int(y[r].sum()),
            "eligible_positives": int(count[mask].sum()),
            "source_mass_mean": float(total[mask].mean()),
            "moved_sham_target_mass": int(
                0.5 * abs(t["surrogate"][r] - t["sham"][r]).sum()
            ),
            "fixed_A": int(test.sum()),
            "supported_A": int(supported.sum()),
        }
        metrics = {}
        for name, prob in prior.items():
            ball_mass = np.add.reduceat(prob * g["nearA"], st)[test]
            gold_mass = np.zeros(test.sum())
            gold_mass[supported] = prob[tgt[supported]]
            rank = np.zeros(len(f), "i2")
            for j in np.flatnonzero(test):
                sl = slice(off[j], off[j + 1])
                order = np.lexsort((i[sl], -prob[sl]))
                rank[off[j] + order] = np.arange(1, len(order) + 1)
            gt_rank = np.full(test.sum(), 10000, "i4")
            gt_rank[supported] = rank[tgt[supported]]
            ball_rank = np.minimum.reduceat(np.where(g["nearA"], rank, 10000), st)[test]
            values = {}
            for tag, use in [
                ("all", np.ones(test.sum(), bool)),
                ("supported", supported),
            ]:
                values[tag] = {
                    "ball_mass": float(ball_mass[use].mean()),
                    "nearest_mass": float(gold_mass[use].mean()),
                    "nearest_recall": {
                        str(k): float((gt_rank[use] <= k).mean()) for k in [1, 5, 10]
                    },
                    "ball_recall": {
                        str(k): float((ball_rank[use] <= k).mean()) for k in [1, 5, 10]
                    },
                }
            metrics[name] = values
        report["splits"][wave] = {"coverage": cov, "metrics": metrics}
    save("target", report)
    print("fit coverage", report["splits"]["fit"]["coverage"], flush=True)


if __name__ == "__main__":
    main()
