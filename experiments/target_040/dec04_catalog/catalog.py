"""Estimate repeatability and time-stable listing attributes from a bounded past train panel."""

import json
import hashlib

import numpy as np
import polars as pl
from scipy import sparse
from scipy.stats import spearmanr
from experiments.target_040.dec04_signal.collaborative import DISK
from experiments.target_040.dec04_signal.competition import FLAT, load
from experiments.target_040.dec04_transition.transition import HOST

OUT = HOST / "dec04_catalog"
DAY = 86400.0


def fit_age(a, b, days):
    valid = (a < 0.9843) & (b < 0.9843) & (b > a)
    a = a[valid]
    b = b[valid]
    dy = days[valid]

    def design(q):
        raw = q * 64
        k = np.clip(raw.astype("i4"), 1, 62)
        w = raw - k
        return sparse.csr_matrix(
            (
                np.column_stack([1 - w, w]).ravel(),
                np.column_stack([k, k + 1]).ravel(),
                np.arange(0, 2 * len(q) + 1, 2),
            ),
            shape=(len(q), 64),
        )

    x = design(b) - design(a)
    ix = np.arange(len(dy))
    fit = ix % 5 != 0
    xx = x[fit]
    y = dy[fit]
    weights = np.ones(len(y))
    prior = np.diag(np.r_[1.0, 1.0, np.full(62, 1e-8)])
    for _ in range(5):
        ww = xx.multiply(weights[:, None])
        sol = np.linalg.solve((xx.T @ ww).toarray() + prior, xx.T @ (weights * y))
        err = np.abs(xx @ sol - y)
        weights = 1 / np.maximum(err, 0.02)
    diff = x[~fit] @ sol - dy[~fit]
    return sol, {
        "train_pairs": int(fit.sum()),
        "held_pairs": int((~fit).sum()),
        "median_abs_days": float(np.median(np.abs(diff))),
        "p90_abs_days": float(np.quantile(np.abs(diff), 0.9)),
    }


def age(raw, knots):
    # The upper endpoint is censored at 63/64. Keep it as a lower-bound age.
    return np.maximum(np.interp(np.asarray(raw) * 64, np.arange(64), knots), 0.0)


def fit():
    OUT.mkdir(exist_ok=True, parents=True)
    ids = np.load(DISK / "fit-fidx.npy")
    f = pl.read_parquet(FLAT / "train/feeds.parquet")
    f = f[ids]
    ts = f["timestamp"].to_numpy()
    assert np.all(ts[1:] >= ts[:-1])
    assert ts.max() < min(
        pl.read_parquet(FLAT / s / "feeds.parquet", columns=["timestamp"])[
            "timestamp"
        ].min()
        for s in ("val", "test")
    )
    n = f["M"].to_numpy().astype("i8")
    co = f["cand_off"].to_numpy()
    off = n.cumsum() - n
    g = np.repeat(np.arange(len(n), dtype="i4"), n)
    r = co[g] + np.arange(len(g)) - off[g]
    item = np.asarray(load("train", "cand_item_id")[r])
    cats = np.asarray(load("train", "cand_category_id")[r])
    fs = np.zeros((len(g), 5), "f4")
    for j in range(5):
        fs[:, j] = load("train", f"cand_f{j + 1}")[r]
    del r
    uq, inv = np.unique(item, return_inverse=True)
    inv = inv.astype("i4")
    del item
    cnt = np.bincount(inv, minlength=len(uq)).astype("i4")
    first = np.full(len(uq), len(g), "i4")
    last = np.zeros(len(uq), "i4")
    ix = np.arange(len(g), dtype="i4")
    np.minimum.at(first, inv, ix)
    np.maximum.at(last, inv, ix)
    a = first
    b = last
    u = f["user_id"].to_numpy()
    dt = (ts[g[b]].astype("f8") - ts[g[a]]) / DAY
    eligible = np.flatnonzero(
        (dt >= 1) & (u[g[b]] != u[g[a]]) & (u[g[b]] > 0) & (u[g[a]] > 0)
    )
    rng = np.random.default_rng(20261204)
    hold = np.sort(rng.choice(eligible, min(len(eligible), 400000), replace=False))
    fa, fb = fs[a[hold]], fs[b[hold]]
    hc = cats[b[hold]]
    shuffle = np.arange(len(hold))
    for c in np.unique(hc):
        sl = np.flatnonzero(hc == c)
        shuffle[sl] = rng.permutation(sl)
    stable = {}
    for j in range(5):
        x, y = fa[:, j], fb[:, j]
        delta = y - x
        stable[f"f{j + 1}"] = dict(
            pearson=float(np.corrcoef(x, y)[0, 1]),
            spearman=float(spearmanr(x, y).statistic),
            same_category_shuffled_spearman=float(spearmanr(x, y[shuffle]).statistic),
            same_value=float(np.mean(x == y)),
            median_abs_change=float(np.median(np.abs(delta))),
            nondecreasing=float(np.mean(delta >= 0)),
        )
    knots, agem = fit_age(fa[:, 3], fb[:, 3], dt[hold])
    # Store listing birth relative to end-of-train in days; only the last train observation is used.
    day = (ts[g[b]].astype("f8") - ts[-1]) / DAY
    born = day - age(fs[b, 3], knots)
    avg = np.column_stack(
        [np.bincount(inv, weights=fs[:, j], minlength=len(uq)) / cnt for j in (0, 1, 4)]
    )
    catalog = np.column_stack(
        [born, fs[b, 4], avg[:, 2], avg[:, 0], avg[:, 1], fs[b, 3] >= 0.9843]
    ).astype("f4")
    np.save(OUT / "item-ids.npy", uq)
    np.save(OUT / "properties.npy", catalog)
    np.save(OUT / "item-count.npy", cnt)
    np.savez(
        OUT / "constants.npz",
        f4_knots=knots,
        t0=ts[-1],
        native_cat=cats[b].astype("i1"),
    )
    # Compact row-aligned input for the independent region recovery. No click labels are read.
    np.save(OUT / "source-feed-indices.npy", ids)
    np.save(OUT / "source-offsets.npy", np.r_[off, len(g)])
    np.save(OUT / "source-item.npy", inv)
    np.save(OUT / "source-f2.npy", fs[:, 1])
    np.save(OUT / "source-f1.npy", fs[:, 0])
    report = dict(
        train_feeds=len(ids),
        train_items=len(uq),
        train_impressions=len(g),
        roster_sha256=hashlib.sha256(ids.astype("<i8")).hexdigest(),
        source_max_timestamp=int(ts.max()),
        eligible_repeat_items=len(eligible),
        cross_buyer_repeat_pairs=len(hold),
        median_gap_days=float(np.median(dt[hold])),
        stability=stable,
        age=agem,
        age_knots_days=knots.tolist(),
    )
    (OUT / "catalog.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: v for k, v in report.items() if k != "age_knots_days"}, flush=True)


if __name__ == "__main__":
    fit()
