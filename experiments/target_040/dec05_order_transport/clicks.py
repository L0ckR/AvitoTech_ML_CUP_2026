"""Measure transfer of a previously learned production order to randomized click ranking."""

import argparse
import json
from types import SimpleNamespace
import numpy as np
import polars as pl
from .. import validation
from ..dec04_ensemble.mixer import C, layout
from ..dec04_readout.ridge import bootstrap, fisher, score
from ..dec04_signal.competition import load
from ..dec04_signal.fit import center
from ..dec05_item_motion.fit import FULL, STRICT, chosen, params, prior_fn, sd
from ..fdx_pilot import blend, verify
from .position import data
from .retrieve import OUT

ARMS = ("control", "single", "joint", "placebo", "matched_placebo", "teacher_only")


def design(split, mode, anchors=False):
    f, n, _, rawx, sets = data(split, anchors)
    coef = np.load(OUT / ("position-anchors.npz" if anchors else "position.npz"))
    cols = rawx.shape[1]
    features = [rawx]
    pos = {}
    for key in ("control", "single", "joint", "placebo"):
        inferred = rawx @ coef[key]
        features.append(center(inferred[:, None], n))
        pos[key] = len(features) + cols - 2
    x = np.column_stack(features)
    shared = np.r_[sets["control"], pos["control"]]
    cols = {
        key: np.unique(np.r_[shared, sets[key], pos[key]])
        for key in ("control", "single", "joint", "placebo")
    }
    cols["teacher_only"] = np.array([pos["joint"]])
    raw = np.load(
        (C / "fdx-pilot-all" / f"fdx-{split}.npy")
        if mode == "historical"
        else C / "dec04_neural/e125-checkpoints" / f"source-{split}.npy"
    )
    return f, n, raw, x, cols


def main(mode, anchors=False):
    folder = OUT / (f"anchor-{mode}" if anchors else mode)
    folder.mkdir(exist_ok=True, parents=True)
    f, n, raw, x, sets = design("val", mode, anchors)
    dim = x.shape[1]
    _, off, _, g = layout("val")
    ft, ot, nt, gt = layout("test")
    ref = FULL if mode == "historical" else STRICT
    prefix = "" if mode == "historical" else "control-"
    bases = {k: np.load(ref / f"{prefix}{k}-val.npy") for k in ("oof", "temporal")}
    y = load("val", "cand_target")
    ts, user, fi = (f[k].to_numpy() for k in ("timestamp", "user_id", "feed_id"))
    tu = ft["user_id"].to_numpy()
    key = np.column_stack((fi[g], load("val", "cand_item_id")))
    label = verify.validation_frame(
        SimpleNamespace(raw=blend.TEMPLATE.parent, flat=blend.FLAT), f, g, key
    )
    np.testing.assert_array_equal(y, label["target"].to_numpy())
    gid = np.where(user > 0, user, -1 - fi.astype("i8"))
    un, ix = np.unique(gid, return_inverse=True)
    fold = (np.random.default_rng(20261205).permutation(len(un)) % 5)[ix]
    old = ts <= validation.FIT_END
    late = ts > validation.TUNE_END
    early = ~(old | late)
    allow = ~np.isin(user, tu[tu > 0])
    tm = old & allow & ~np.isin(user, user[(~old) & (user > 0)])
    clean = early & allow & ~np.isin(user, user[late & (user > 0)])
    assert tm.sum() == 7492 and clean.sum() == 2052
    prior = prior_fn(mode, raw, y, n, (allow, tm, fold))
    preds = {a: {k: p.copy() for k, p in bases.items()} for a in ARMS}
    weights = {a: [] for a in ARMS}
    configs = []
    scale = (
        {k: sd(v, off, n, g) / sd(raw, off, n, g) for k, v in bases.items()}
        if mode == "historical"
        else None
    )
    for k in range(-1, 5):
        phase = "temporal" if k < 0 else "oof"
        keep = tm if k < 0 else tm & (fold != k)
        fin = keep if k < 0 else allow & (fold != k)
        tune = clean if k < 0 else early & allow & (fold != k)
        held = ~old if k < 0 else fold == k
        if k >= 0:
            assert not np.intersect1d(gid[held], gid[fin | tune]).size
        inner = prior(k, keep, "fit")
        final = inner if k < 0 else prior(k, fin, "full")
        hr = held[g]
        rr = tune[g]
        if mode == "strict":
            np.testing.assert_allclose(final[hr], bases[phase][hr], atol=3e-4, rtol=0.0)
            tb = inner[rr]
            tscale = 1.0
        elif k < 0:
            tb = bases[phase][rr]
            tscale = scale[phase][rr]
        else:
            tb = raw[rr]
            tscale = 1.0
        st = fisher(x, inner, y, n, keep)
        fs = st if k < 0 else fisher(x, final, y, n, fin)
        coef = {}
        full = {}
        for name, c in sets.items():
            w = np.zeros(dim, "f4")
            w[c] = params(st, c)
            coef[name] = w
            w = np.zeros(dim, "f4")
            w[c] = params(fs, c)
            full[name] = w
        xx = x[rr]
        yy = y[rr]
        ns = n[tune]
        ctrl = coef["control"]
        cf = full["control"]
        d = xx @ ctrl * tscale
        alpha, _ = chosen(tb, d, yy, ns)
        ww = {"control": alpha * cf}
        cfg = {"fold": k, "control": alpha}
        for name in ("single", "joint", "placebo"):
            trial = xx @ (coef[name] - ctrl) * tscale
            a, _ = chosen(tb + alpha * d, trial, yy, ns)
            ww[name] = alpha * cf + a * (full[name] - cf)
            cfg[name] = a
        ww["matched_placebo"] = alpha * cf + cfg["joint"] * (full["placebo"] - cf)
        a, _ = chosen(tb, xx @ coef["teacher_only"] * tscale, yy, ns)
        ww["teacher_only"] = a * full["teacher_only"]
        cfg["teacher_only"] = a
        for name, w in ww.items():
            effect = x[hr] @ w
            if mode == "historical":
                effect *= scale[phase][hr]
            preds[name][phase][hr] = bases[phase][hr] + effect
            if k >= 0:
                weights[name].append(w)
        configs.append(cfg)
        print(mode, cfg, flush=True)
    del x, prior
    official, sig = validation.organizer_scorer(C / "baseline.zip")
    r = dict(
        official=sig,
        configs=configs,
        mode=mode,
        fit_feeds=int(tm.sum()),
        early_tune=int(clean.sum()),
        waves={},
    )
    for wave, phase, mask in [
        ("all", "oof", np.full(len(n), True)),
        ("early", "temporal", early),
        ("late", "temporal", late),
    ]:
        by = {}
        plans = {"base": bases[phase], **{a: q[phase] for a, q in preds.items()}}
        for name, p in plans.items():
            by[name] = score(n, y, p)[mask]
            valid = official(
                label.select("feed_id", "target")
                .with_columns(pl.Series("score", p))
                .filter(mask[g])
            )
            np.testing.assert_allclose(
                valid["ndcg"], by[name].mean(), atol=1.0e-10, rtol=0.0
            )
            assert valid["groups"] == int(mask.sum())
            if name in ("joint", "control", "matched_placebo") and wave != "early":
                np.save(folder / f"{name}-{phase}-val.npy", p)
        metrics = dict(ndcg={a: float(v.mean()) for a, v in by.items()}, paired={})
        for a, b in [
            ("control", "base"),
            ("joint", "control"),
            ("joint", "single"),
            ("joint", "base"),
            ("joint", "placebo"),
            ("joint", "matched_placebo"),
            ("teacher_only", "base"),
        ]:
            d = by[a] - by[b]
            metrics["paired"][f"{a}_vs_{b}"] = dict(
                delta=float(d.mean()), ci95=bootstrap(d, user[mask], fi[mask], 72353)
            )
        r["waves"][wave] = metrics
        print(mode, wave, metrics["ndcg"], flush=True)
    (folder / "val.json").write_text(json.dumps(r, indent=2) + "\n")
    _, nt, rt, xt, _ = design("test", mode, anchors)
    base = np.load(ref / f"{prefix}test.npy")
    tscale = sd(base, ot, nt, gt) / sd(rt, ot, nt, gt) if mode == "historical" else 1.0
    keys = np.column_stack((ft["feed_id"].to_numpy()[gt], load("test", "cand_item_id")))
    r["test"] = {}
    for name in ("joint", "control", "matched_placebo", "teacher_only"):
        p = base + (xt @ np.mean(weights[name], axis=0)) * tscale
        assert np.isfinite(p).all()
        np.save(folder / f"{name}-test.npy", p)
        if name == "joint":
            r["test"] = blend.serialize_submission(
                folder / "submission-joint.parquet", p, keys, blend.TEMPLATE
            )
    (folder / "results.json").write_text(json.dumps(r, indent=2) + "\n")
    print(r["test"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("strict", "historical"))
    p.add_argument("--anchors", action="store_true")
    args = p.parse_args()
    main(args.mode, args.anchors)
