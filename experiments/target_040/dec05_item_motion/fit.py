"""Buyer-nested and forward-time listwise calibration of embedding motion."""

import argparse
import json
from types import SimpleNamespace
import numpy as np
import polars as pl
from .. import validation
from ..dec04_ensemble.mixer import C, HOST, layout
from ..dec04_readout.ridge import bootstrap, fisher, fit, score, zscore
from ..dec04_signal.competition import load
from ..dec04_signal.fit import center
from ..dec05_competitors.fit import design as control_design
from ..fdx_pilot import blend, verify
from .features import COMMON, CLASSIC, JOINT, OUT

STRICT = HOST / "dec05_competitors/ep2"
FULL = HOST / "dec04_ensemble/historical"
ALPHA = (0.0, 0.2, 0.5, 1.0)
ARMS = (
    "magnitude",
    "classic",
    "joint",
    "placebo",
    "motion_only",
    "placebo_only",
    "matched_placebo",
    "matched_placebo_only",
)


def design(split, mode):
    f, off, n, g = layout(split)
    raw = np.load(
        (C / "fdx-pilot-all" / f"fdx-{split}.npy")
        if mode == "historical"
        else (C / "dec04_neural/e125-checkpoints" / f"source-{split}.npy")
    )
    p = np.tanh(zscore(raw, n))
    v = np.load(OUT / f"{split}-features.npy", mmap_mode="r")
    m = len(COMMON)
    j = len(CLASSIC) + len(JOINT)
    base = np.column_stack([v[:, :m], v[:, [1, 2, 3, 7, 9]] * p[:, None]])
    chunks = [center(base, n)]
    sets = {"magnitude": np.arange(base.shape[1])}
    for nm, column in [("joint", m), ("placebo", m + j)]:
        geom = v[:, column : column + j]
        xy = center(
            np.column_stack(
                [geom, geom[:, [0, 1, 4, 5, 7, 13, 16, 19, 21]] * p[:, None]]
            ),
            n,
        )
        start = sum(a.shape[1] for a in chunks)
        sets[nm] = np.r_[sets["magnitude"], np.arange(start, start + xy.shape[1])]
        if nm == "joint":
            sets["classic"] = np.r_[sets["magnitude"], start, start + 1]
        chunks.append(xy)
    x = np.column_stack(chunks)
    assert np.isfinite(x).all()
    return f, off, n, g, raw, x, sets


def params(st, c):
    h, g, f = st
    return fit((h[np.ix_(c, c)], g[c], f), len(c), 0.5)


def prior_fn(mode, raw, y, n, partition):
    if mode == "historical":
        return lambda k, mask, phase: raw
    f, n0, an, c, cols = control_design("ep2", "val", placebo=False)
    np.testing.assert_array_equal(n0, n)
    x = c[:, cols["control"]].copy()
    del c
    config = json.loads((STRICT / "metrics.json").read_text())["configs"]["control"]
    full, tm, fold = partition

    def accum(mask):
        part = [fisher(x, an, y, n, mask & (fold == k)) for k in range(5)]
        return tuple(sum(v[i] for v in part) for i in range(3)), part

    states = {"fit": accum(tm), "full": accum(full)}

    def at(k, mask, phase):
        # Refit the exact previous strong model without exposing the held buyer's
        # validation labels indirectly through other folds' previous predictions.
        cfg = next(r for r in config if r["k"] == k)
        st, pp = states[phase]
        sel = st if k < 0 else tuple(a - b for a, b in zip(st, pp[k]))
        w = cfg["alpha"] * fit(sel, x.shape[1], cfg["ridge"])
        return (an + x @ w).astype("f4")

    return at


def sd(a, off, n, g):
    z = a - np.repeat(np.add.reduceat(a.astype("f8"), off) / n, n)
    return np.sqrt(np.add.reduceat(z * z, off) / n).clip(0.05)[g].astype("f4")


def chosen(base, d, truth, n):
    choices = [float(score(n, truth, base + alpha * d).mean()) for alpha in ALPHA]
    k = np.argmax(choices)
    return ALPHA[k], choices


def main(mode):
    folder = OUT / mode
    folder.mkdir(exist_ok=True, parents=True)
    f, off, n, g, raw, x, sets = design("val", mode)
    ref = FULL if mode == "historical" else STRICT
    prefix = "" if mode == "historical" else "control-"
    bases = {k: np.load(ref / f"{prefix}{k}-val.npy") for k in ("oof", "temporal")}
    ftest, _, _, _ = layout("test")
    y = load("val", "cand_target")
    ts = f["timestamp"].to_numpy()
    user = f["user_id"].to_numpy()
    fi = f["feed_id"].to_numpy()
    tu = ftest["user_id"].to_numpy()
    keys = np.column_stack((fi[g], load("val", "cand_item_id")))
    labels = verify.validation_frame(
        SimpleNamespace(raw=blend.TEMPLATE.parent, flat=blend.FLAT), f, g, keys
    )
    np.testing.assert_array_equal(y, labels["target"].to_numpy())
    gid = np.where(user > 0, user, -1 - fi.astype("i8"))
    un, ix = np.unique(gid, return_inverse=True)
    fold = (np.random.default_rng(20261205).permutation(len(un)) % 5)[ix]
    old = ts <= validation.FIT_END
    late = ts > validation.TUNE_END
    early = ~(old | late)
    allow = ~np.isin(user, tu[tu > 0])
    tm = old & allow & ~np.isin(user, user[(~old) & (user > 0)])
    clean_early = early & allow & ~np.isin(user, user[late & (user > 0)])
    assert tm.sum() == 7492 and clean_early.sum() == 2052 and late.sum() == 4811
    prior = prior_fn(mode, raw, y, n, (allow, tm, fold))
    preds = {k: {m: v.copy() for m, v in bases.items()} for k in ARMS}
    weights = {k: [] for k in ARMS}
    configs = []
    dim = x.shape[1]
    raw_sd = sd(raw, off, n, g)
    base_scales = {
        k: sd(v, off, n, g) / raw_sd if mode == "historical" else 1.0
        for k, v in bases.items()
    }
    for k in range(-1, 5):
        phase = "temporal" if k < 0 else "oof"
        held = ~old if k < 0 else fold == k
        mask1 = tm if k < 0 else tm & (fold != k)
        mask2 = mask1 if k < 0 else allow & (fold != k)
        tune = clean_early if k < 0 else early & allow & (fold != k)
        if k >= 0:
            assert not np.intersect1d(gid[held], gid[mask2 | tune]).size
        inner = prior(k, mask1, "fit")
        final = inner if k < 0 else prior(k, mask2, "full")
        held_rows = held[g]
        if mode == "strict":
            tol = np.max(np.abs(final[held_rows] - bases[phase][held_rows]))
            if tol > 3.0e-4:
                raise ValueError(f"Strict parent fold mismatch {k}: {tol}")
            tune_base = inner
            tune_scale = 1.0
        elif k < 0:
            tune_base = bases["temporal"]
            tune_scale = base_scales["temporal"][tune[g]]
        else:
            # The archived ensemble combines several prior val-trained components.
            # Select nuisance and angular weights on frozen FDX in inner OOF.
            tune_base = raw
            tune_scale = 1.0
        stats = fisher(x, inner, y, n, mask1)
        fullstats = stats if k < 0 else fisher(x, final, y, n, mask2)
        coef = {}
        newcoef = {}
        for name, c in sets.items():
            w = np.zeros(dim, "f4")
            w[c] = params(stats, c)
            coef[name] = w
            wf = np.zeros(dim, "f4")
            wf[c] = params(fullstats, c)
            newcoef[name] = wf
        rr = tune[g]
        xx = x[rr]
        p = tune_base[rr]
        yy = y[rr]
        ns = n[tune]
        m = coef["magnitude"]
        mf = newcoef["magnitude"]
        md = xx @ m * tune_scale
        alpha, cgrid = chosen(p, md, yy, ns)
        ws = {"magnitude": alpha * mf}
        cfg = dict(
            k=k,
            tune=int(tune.sum()),
            parent_max_abs_error=(float(tol) if mode == "strict" else None),
            magnitude=dict(scale=alpha, scores=cgrid),
        )
        for name, wp in [
            ("classic", "classic"),
            ("joint", "joint"),
            ("placebo", "placebo"),
            ("motion_only", "joint"),
            ("placebo_only", "placebo"),
        ]:
            only = name.endswith("only")
            base = p if only else p + alpha * md
            d = xx @ (coef[wp] - m) * tune_scale
            scale, grid = chosen(base, d, yy, ns)
            ws[name] = scale * (newcoef[wp] - mf) + (0 if only else alpha) * mf
            cfg[name] = dict(scale=scale, scores=grid)
        # Also evaluate the placebo at the exact attenuation selected for real
        # geometry. This separates the change of direction from the tuning rule.
        ws["matched_placebo"] = alpha * mf + cfg["joint"]["scale"] * (
            newcoef["placebo"] - mf
        )
        ws["matched_placebo_only"] = cfg["motion_only"]["scale"] * (
            newcoef["placebo"] - mf
        )
        for name, w in ws.items():
            diff = x[held_rows] @ w
            if mode == "historical":
                diff *= base_scales[phase][held_rows]
            preds[name][phase][held_rows] = bases[phase][held_rows] + diff
            if k >= 0:
                weights[name].append(w)
        configs.append(cfg)
        print(
            mode,
            "fold",
            k,
            {key: v["scale"] for key, v in cfg.items() if isinstance(v, dict)},
            flush=True,
        )
    del x, prior
    official, sha = validation.organizer_scorer(C / "baseline.zip")
    rec = dict(
        mode=mode,
        official=sha,
        historical_fit=int(tm.sum()),
        early_tune=int(clean_early.sum()),
        val_buyer_folds=5,
        configs=configs,
        features=dict(common=COMMON, classic=CLASSIC, paired=JOINT),
        waves={},
    )
    comparisons = {
        "magnitude_vs_base": ("magnitude", "base"),
        "classic_vs_magnitude": ("classic", "magnitude"),
        "joint_vs_magnitude": ("joint", "magnitude"),
        "joint_vs_classic": ("joint", "classic"),
        "joint_vs_placebo": ("joint", "placebo"),
        "joint_vs_matched_placebo": ("joint", "matched_placebo"),
        "joint_vs_base": ("joint", "base"),
        "motion_only_vs_base": ("motion_only", "base"),
        "motion_only_vs_placebo_only": ("motion_only", "placebo_only"),
        "motion_only_vs_matched_placebo": ("motion_only", "matched_placebo_only"),
    }
    for wave, phase, mask in [
        ("all", "oof", np.full(len(n), True)),
        ("early", "temporal", early),
        ("late", "temporal", late),
    ]:
        assessments = {"base": bases[phase]}
        assessments.update({key: v[phase] for key, v in preds.items()})
        by = {}
        for name, p in assessments.items():
            per = score(n, y, p)[mask]
            by[name] = per
            v = official(
                labels.select("feed_id", "target")
                .with_columns(pl.Series("score", p))
                .filter(mask[g])
            )
            np.testing.assert_allclose(per.mean(), v["ndcg"], atol=1.0e-10, rtol=0.0)
            assert v["groups"] == int(mask.sum())
            if wave != "early" and name != "base":
                np.save(folder / f"{name}-{phase}-val.npy", p)
        row = dict(ndcg={key: float(v.mean()) for key, v in by.items()}, paired={})
        for name, (a, b) in comparisons.items():
            delta = by[a] - by[b]
            row["paired"][name] = dict(
                delta=float(delta.mean()),
                ci95=bootstrap(delta, user[mask], fi[mask], 66219),
            )
        rec["waves"][wave] = row
        print(mode, wave, row["ndcg"], flush=True)
    (folder / "val.json").write_text(json.dumps(rec, indent=2) + "\n")
    ft, ot, nt, gt, rt, xt, _ = design("test", mode)
    base = np.load(ref / f"{prefix}test.npy")
    tsd = sd(base, ot, nt, gt) / sd(rt, ot, nt, gt) if mode == "historical" else 1.0
    tk = np.column_stack((ft["feed_id"].to_numpy()[gt], load("test", "cand_item_id")))
    rec["test"] = {}
    for name in ARMS:
        p = base + (xt @ np.mean(weights[name], axis=0)) * tsd
        assert np.isfinite(p).all()
        np.save(folder / f"{name}-test.npy", p)
        if name in ("joint", "motion_only", "magnitude"):
            rec["test"][name] = blend.serialize_submission(
                folder / f"submission-{name}.parquet", p, tk, blend.TEMPLATE
            )
    (folder / "results.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(mode, rec["test"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("strict", "historical"))
    main(p.parse_args().mode)
