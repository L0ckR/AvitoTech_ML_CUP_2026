"""Measure causal transition evidence against the previous strict and historical ensembles."""

import argparse
import json

import numpy as np
import polars as pl
from experiments.target_040 import validation
from experiments.target_040.dec04_ensemble.mixer import layout
from experiments.target_040.dec04_readout.ridge import (
    CACHE,
    FLAT,
    bootstrap,
    digest,
    fisher,
    fit,
    score,
    zscore,
)
from .transition import HOST, OUT

COMP = {
    "historical": (HOST / "dec04_ensemble/historical", CACHE / "fdx-pilot-all", "fdx"),
    "strict": (
        HOST / "dec04_ensemble/strict-content",
        CACHE / "dec04_neural/content",
        "source",
    ),
}
ARMS = (
    "global_llr",
    "within_llr",
    "combined_llr",
    "global_fit",
    "combined_fit",
    "gated_fit",
)
ALPHAS = (0.0, 0.05, 0.15, 0.4, 1.0)


def design(split, n, anchor):
    matrices = []
    for src in (OUT, OUT / "category"):
        a = np.load(src / f"{split}-features.npy", mmap_mode="r")
        assert len(a) == n.sum() and np.isfinite(a).all()
        matrices.append(
            np.column_stack(
                [np.clip(zscore(a[:, j], n), -4, 4) for j in range(a.shape[1])]
            )
        )
    small = np.column_stack(matrices)
    gate = np.tanh(anchor)
    return np.column_stack([small, small * gate[:, None]]).astype("f4")


def coef(arm, stats):
    dim = {"global_fit": 8, "combined_fit": 16, "gated_fit": 32}
    if arm in dim:
        return fit(stats, dim[arm], 0.35)
    w = np.zeros(16, "f4")
    ids = {
        "global_llr": [2, 6],
        "within_llr": [10, 14],
        "combined_llr": [2, 6, 10, 14],
    }[arm]
    w[ids] = 1.0 / len(ids)
    return w


def shift(x, anchor, n, w):
    return zscore(anchor + x[:, : len(w)] @ w, n) - anchor


def main(
    name,
    *,
    references=COMP,
    out_root=OUT,
    feature_fn=design,
    arms=ARMS,
    coefficient=coef,
    diagnostic_columns=(2, 6, 10, 14),
    diagnostic_arms=(),
):
    folder, source, tag = references[name]
    out = out_root / name
    out.mkdir(exist_ok=True, parents=True)
    f, _, n, _ = layout("val")
    tf, _, nt, _ = layout("test")
    y = np.load(FLAT / "val/cand_target.npy")
    raw = lambda split: np.load(source / f"{tag}-{split}.npy")
    a = zscore(raw("val"), n)
    x = feature_fn("val", n, a)
    u = f["user_id"].to_numpy()
    fi = f["feed_id"].to_numpy()
    tu = tf["user_id"].to_numpy()
    t = f["timestamp"].to_numpy()
    ft = t <= validation.FIT_END
    er = (t > validation.FIT_END) & (t <= validation.TUNE_END)
    lr = t > validation.TUNE_END
    banned = np.r_[tu, u[~ft]]
    fmask = ft & ~np.isin(u, banned[banned > 0])
    allow = ~np.isin(u, tu[tu > 0])
    group = np.where(u > 0, u, -1 - fi.astype("i8"))
    fold = pl.Series(group).hash(seed=20261204).to_numpy() % 5
    assert (fmask.sum(), er.sum(), lr.sum()) == (7492, 2069, 4811)
    ss = fisher(x, a, y, n, fmask)
    base = {mode: np.load(folder / f"{mode}-val.npy") for mode in ("oof", "temporal")}
    m = np.repeat(er, n)
    bx = base["temporal"][m]
    y0 = y[m]
    ns = n[er]
    xx = x[m]
    aa = a[m]
    init = float(score(ns, y0, bx).mean())
    trials = [dict(arm="identity", alpha=0.0, early=init)]
    for arm in arms:
        w = coefficient(arm, ss)
        change = shift(xx, aa, ns, w)
        for alpha in ALPHAS[1:]:
            trials.append(
                dict(
                    arm=arm,
                    alpha=alpha,
                    early=float(score(ns, y0, bx + alpha * change).mean()),
                )
            )
    chosen = max(trials, key=lambda t: t["early"])
    # Best positive weight is an explicit ablation even when early selects the reference.
    candidate = max(trials[1:], key=lambda t: t["early"])
    print(name, "choice", chosen, "nonzero", candidate, flush=True)
    featurescore = {}
    for col in diagnostic_columns:
        values = score(n, y, x[:, col])
        featurescore[col] = dict(
            early=float(values[er].mean()),
            late=float(values[lr].mean()),
            all=float(values.mean()),
        )
    sub = [fisher(x, a, y, n, allow & (fold == k)) for k in range(5)]
    allstats = [sum(sj[k] for sj in sub) for k in range(3)]
    weights = {}
    reports = {}
    train_rows = np.repeat(ft, n)
    wanted = [chosen, candidate] + [
        max((t for t in trials if t["arm"] == key), key=lambda t: t["early"])
        for key in diagnostic_arms
    ]
    recipes = {t["arm"]: t for t in wanted}
    for recipe in recipes.values():
        arm, alpha = recipe["arm"], recipe["alpha"]
        if arm in reports:
            continue
        reports[arm] = {}
        if arm != "identity":
            w = coefficient(arm, ss)
            fshift = shift(x, a, n, w)
            fshift[train_rows] = 0.0
            oo = np.zeros_like(a)
            ww = []
            for k, substat in enumerate(sub):
                mask = fold == k
                assert not np.intersect1d(group[mask], group[allow & ~mask]).size
                stat = [v - g for v, g in zip(allstats, substat, strict=True)]
                wf = coefficient(arm, stat)
                rr = np.repeat(mask, n)
                oo[rr] = shift(x[rr], a[rr], n[mask], wf)
                ww.append(wf)
            weights[arm] = np.stack(ww)
            np.savez(out / f"{arm}-weights.npz", forward=w, oof=weights[arm])
        for mode, delta in [
            ("temporal", fshift if arm != "identity" else 0.0),
            ("oof", oo if arm != "identity" else 0.0),
        ]:
            zz = (base[mode] + alpha * delta).astype("f4")
            save = out / f"{arm}-{mode}-val.npy"
            np.save(save, zz)
            baseper = score(n, y, base[mode])
            per = score(n, y, zz)
            official, _ = validation.organizer_scorer(CACHE / "baseline.zip")
            waves = {"early": er, "late": lr}
            if mode == "oof":
                waves["all"] = np.ones_like(ft)
            for wave, mask in waves.items():
                rows = np.repeat(mask, n)
                frame = pl.DataFrame(
                    {
                        "feed_id": np.repeat(fi[mask], n[mask]),
                        "target": y[rows],
                        "score": zz[rows],
                    }
                )
                value = official(frame)["ndcg"]
                np.testing.assert_allclose(
                    value, per[mask].mean(), rtol=0.0, atol=1.0e-10
                )
                dv = (per - baseper)[mask]
                reports[arm][f"{mode}-{wave}"] = dict(
                    score=value,
                    delta=float(dv.mean()),
                    ci95=bootstrap(dv, u[mask], fi[mask], 20261204),
                )
        print(arm, reports[arm]["temporal-late"], reports[arm]["oof-all"], flush=True)
    del x
    at = zscore(raw("test"), nt)
    tx = feature_fn("test", nt, at)
    test = np.load(folder / "test.npy")
    for arm, result in reports.items():
        rec = recipes[arm]
        if arm == "identity":
            z = test
        else:
            acc = np.zeros_like(at, dtype="f8")
            for w in weights[arm]:
                acc += shift(tx, at, nt, w)
            z = (test + rec["alpha"] * acc / len(weights[arm])).astype("f4")
        assert len(z) == 2_904_806 and np.isfinite(z).all()
        testfile = out / f"{arm}-test.npy"
        np.save(testfile, z)
        result["test_sha256"] = digest(testfile)
    report = dict(
        selected=chosen,
        best_nonzero=candidate,
        measured_policies=recipes,
        trials=trials,
        features_alone=featurescore,
        results=reports,
        validation_feeds=len(n),
        test_feeds=len(nt),
        validation_rows=len(a),
        test_rows=len(test),
        source=str(source),
        baseline=str(folder),
        baseline_oof_sha256=digest(folder / "oof-val.npy"),
        baseline_temporal_sha256=digest(folder / "temporal-val.npy"),
        baseline_test_sha256=digest(folder / "test.npy"),
    )
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("references", nargs="+", choices=COMP)
    for reference in p.parse_args().references:
        main(reference)
