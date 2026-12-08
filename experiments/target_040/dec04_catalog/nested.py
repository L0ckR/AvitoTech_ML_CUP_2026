"""Cross-fit prior and catalog heads relative to fixed train-only logits, with fully nested tuning."""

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
)
from experiments.target_040.dec04_signal.fit import center
from experiments.target_040.dec04_transition.transition import HOST
from .catalog import OUT

DEST = OUT / "nested"
SOURCES = {
    "fdx-priors": (CACHE / "fdx-pilot-all", "fdx"),
    "previous20": (CACHE / "fdx-20pct", "fdx"),
    "strict-e125": (CACHE / "dec04_neural/e125", "source"),
}
POLICIES = ("priors", "priors_numeric", "priors_market", "joint")


def make(split, name):
    f, _, n, g = layout(split)
    d, tag = SOURCES[name]
    raw = np.load(d / f"{tag}-{split}.npy")
    # Preserve the frozen anchor's float32 within-slate differences throughout training.
    a = raw - np.repeat(np.maximum.reduceat(raw, n.cumsum() - n), n)
    p = center(
        np.load(HOST / f"dec04_bounded_features/readout/{split}-features.npy"), n
    )
    cat = np.load(OUT / f"{split}-features.npy", mmap_mode="r")
    m = np.load(OUT / f"market-{split}.npy", mmap_mode="r")
    num = center(cat[:, :16], n)
    geo = center(np.column_stack([m, cat[:, 20:24]]), n)
    inter = np.column_stack(
        [
            num[:, 1] * p[:, 0],
            num[:, 5] * p[:, 2],
            geo[:, 2] * p[:, 5],
            geo[:, 7] * p[:, 0],
            geo[:, 1] * num[:, 0],
            geo[:, 6] * num[:, 5],
        ]
    )
    x = np.column_stack([p, num, geo, np.clip(inter, -4, 4)]).astype("f4")
    sets = {
        "priors": np.arange(p.shape[1]),
        "priors_numeric": np.arange(p.shape[1] + num.shape[1]),
        "priors_market": np.r_[
            np.arange(p.shape[1]),
            np.arange(
                p.shape[1] + num.shape[1], p.shape[1] + num.shape[1] + geo.shape[1]
            ),
        ],
        "joint": np.arange(x.shape[1]),
    }
    return f, n, a, x, sets


def params(st, c, lam):
    h, g, f = st
    return fit((h[np.ix_(c, c)], g[c], f), len(c), lam)


def select(st, c, xx, aa, yy, ns):
    orig = float(score(ns, yy, aa).mean())
    win = (orig, 0.0, 1.0)
    for lam in (0.2, 1.0):
        w = params(st, c, lam)
        diff = xx[:, c] @ w
        for alpha in (0.15, 0.4, 1.0):
            rank = float(score(ns, yy, aa + alpha * diff).mean())
            if rank > win[0]:
                win = (rank, alpha, lam)
    return dict(ndcg=win[0], alpha=win[1], ridge=win[2])


def main(name):
    folder = DEST / name
    folder.mkdir(exist_ok=True, parents=True)
    f, n, a, x, sets = make("val", name)
    tf, _, _, _ = layout("test")
    test_u = tf["user_id"].to_numpy()
    t = f["timestamp"].to_numpy()
    u = f["user_id"].to_numpy()
    fi = f["feed_id"].to_numpy()
    y = np.load(FLAT / "val/cand_target.npy")
    g = np.repeat(np.arange(len(n)), n)
    ft = t <= validation.FIT_END
    early = (t > validation.FIT_END) & (t <= validation.TUNE_END)
    late = t > validation.TUNE_END
    allow = ~np.isin(u, test_u[test_u > 0])
    uf = np.r_[test_u, u[~ft]]
    timefit = ft & ~np.isin(u, uf[uf > 0])
    gid = np.where(u > 0, u, -1 - fi.astype("i8"))
    un, iu = np.unique(gid, return_inverse=True)
    folds = (np.random.default_rng(20261205).permutation(len(un)) % 5)[iu]
    valsets = []
    for mask in (allow, timefit):
        parts = [fisher(x, a, y, n, mask & (folds == k)) for k in range(5)]
        allvals = [sum(q[j] for q in parts) for j in range(3)]
        valsets.append((allvals, parts))
    full, tmp = valsets
    result = {
        k: {"oof": np.empty_like(a), "temporal": a.copy(), "weights": [], "folds": []}
        for k in sets
    }
    for k in [-1, 0, 1, 2, 3, 4]:
        inner = early if k < 0 else early & (folds != k) & allow
        held = np.ones(len(n), bool) if k < 0 else folds == k
        if k < 0:
            s = tmp[0]
            b = tmp[0]
        else:
            assert not np.intersect1d(
                gid[held], gid[(folds != k) & (allow | timefit)]
            ).size
            s = [v - q for v, q in zip(tmp[0], tmp[1][k], strict=True)]
            b = [v - q for v, q in zip(full[0], full[1][k], strict=True)]
        rr = inner[g]
        hv = held[g]
        xx = x[rr]
        aa = a[rr]
        yy = y[rr]
        ns = n[inner]
        for arm, c in sets.items():
            r = result[arm]
            cfg = select(s, c, xx, aa, yy, ns)
            ww = params(b, c, cfg["ridge"]) * cfg["alpha"]
            if k < 0:
                after = (~ft)[g]
                r["temporal"][after] = a[after] + x[after][:, c] @ ww
                r["forward_config"] = cfg
            else:
                r["oof"][hv] = a[hv] + x[hv][:, c] @ ww
                r["weights"].append(ww)
                r["folds"].append(
                    dict(fold=k, held=int(held.sum()), inner=int(inner.sum()), **cfg)
                )
    del x
    _, _, at, xt, testsets = make("test", name)
    official, signature = validation.organizer_scorer(CACHE / "baseline.zip")
    report = {
        "source": name,
        "frozen_scores_sha256": digest(
            SOURCES[name][0] / f"{SOURCES[name][1]}-val.npy"
        ),
        "selection": "outer held buyers excluded from both inner early tuning and final fit; independent early-selected forward model for late",
        "official": signature,
        "arms": {},
    }
    for arm, r in result.items():
        c = testsets[arm]
        te = (at + xt[:, c] @ np.mean(r["weights"], axis=0)).astype("f4")
        assert te.shape == (2904806,) and np.isfinite(te).all()
        np.save(folder / f"{arm}-test.npy", te)
        ww = np.stack(r["weights"])
        np.save(folder / f"{arm}-fold-weights.npy", ww)
        rec = {key: r[key] for key in ("forward_config", "folds")}
        for mode in ("temporal", "oof"):
            zz = r[mode]
            np.save(folder / f"{arm}-{mode}-val.npy", zz)
            ref = result["priors"][mode]
            rank = score(n, y, zz)
            base = score(n, y, ref)
            raw = score(n, y, a)
            for tag, mask in (
                {"early": early, "late": late}
                if mode == "temporal"
                else {"all": np.ones_like(ft), "late": late}
            ).items():
                row = mask[g]
                df = pl.DataFrame(
                    {"feed_id": fi[g[row]], "target": y[row], "score": zz[row]}
                )
                value = official(df)["ndcg"]
                np.testing.assert_allclose(
                    value, rank[mask].mean(), rtol=0.0, atol=1.0e-10
                )
                dv = (rank - base)[mask]
                rec[mode + "-" + tag] = dict(
                    ndcg=value,
                    delta_vs_priors=float(dv.mean()),
                    delta_vs_raw=float((rank - raw)[mask].mean()),
                    ci95_vs_priors=bootstrap(dv, u[mask], fi[mask], 20261204),
                )
        report["arms"][arm] = rec
        print(
            name,
            arm,
            rec["forward_config"],
            rec["temporal-late"],
            rec["oof-all"],
            flush=True,
        )
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("references", nargs="+", choices=SOURCES)
    for ref in p.parse_args().references:
        main(ref)
