"""Fit the same frozen FDX token layer on early val and two matched source cohorts."""

import json

import numpy as np

from ..dec04_readout import ridge
from ..dec05_gradient.select import buyer_fold
from ..fdx_pilot.adapt import temporal_split
from ..fdx_pilot.train import write_array
from .tokens import OUT

ARMS = ("val", "random", "ordered", "shuffled", "domain_contrast")
# Fixed before source token extraction from the prior pairwise validation experiment.
DIM, LAMBDA, TRUST = 116, 5.0, 0.06


def save_stats(name, x, a, y, n, keep):
    p = OUT / f"{name}-fisher.npz"
    if p.is_file():
        return
    h, g, active = ridge.pair_fisher(x, a, y, n, keep)
    tmp = p.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, h=h, g=g, active=active, feeds=int(keep.sum()))
    tmp.replace(p)
    print("fisher", name, int(keep.sum()), active, flush=True)


def read(name):
    with np.load(OUT / f"{name}-fisher.npz") as s:
        return [s["h"], s["g"], int(s["active"])]


def validation_stats():
    v, a, x = ridge.arrays("val", rank_conditional=False)
    n = v["M"].to_numpy()
    u, f = (v[k].to_numpy() for k in ("user_id", "feed_id"))
    meta, fit, _ = temporal_split()
    np.testing.assert_array_equal(meta["feed_id"].to_numpy(), f)
    folds = buyer_fold(u, f, 2)
    eligible = np.isin(np.arange(len(n)), fit)
    key = np.where(u > 0, u, -1 - f.astype("i8"))
    y = np.load(ridge.FLAT / "val/cand_target.npy")
    for k in range(2):
        used = eligible & (folds == k)
        assert not np.intersect1d(key[used], key[~used]).size
        save_stats(f"val{k}", x, a, y, n, used)
    return v, a, x, eligible, folds


def source_stats():
    with np.load(OUT / "source.npz") as source:
        n, y, r = (source[k] for k in ("n", "y", "random"))
    a = np.load(OUT / "fdx-train-logits.npy")
    x = ridge.token_features(
        np.load(OUT / "fdx-train.npy", mmap_mode="r"), a, n, rank_conditional=False
    )
    save_stats("random", x, a, y, n, r)
    save_stats("ordered", x, a, y, n, ~r)
    permuted = y.copy()
    rng = np.random.default_rng(20261205)
    offs = n.cumsum() - n
    for i in np.flatnonzero(r):
        rng.shuffle(permuted[offs[i] : offs[i] + n[i]])
    np.testing.assert_array_equal(
        np.add.reduceat(permuted, offs), np.add.reduceat(y, offs)
    )
    save_stats("shuffled", x, a, permuted, n, r)
    source_scores = ridge.score(n, y, a)
    return {
        name: {
            "feeds": int(mask.sum()),
            "rows": int(n[mask].sum()),
            "clicks": int(y[np.repeat(mask, n)].sum()),
            "frozen_fdx_insample_ndcg": float(source_scores[mask].mean()),
        }
        for name, mask in (("random", r), ("ordered", ~r))
    }


def run():
    v, a, x, eligible, folds = validation_stats()
    if not (OUT / "tokens.json").is_file():
        raise FileNotFoundError("Run the train token export before fitting")
    source_summary = source_stats()
    parts = [read(f"val{i}") for i in range(2)]
    source = {arm: read(arm) for arm in ("random", "ordered", "shuffled")}
    hr, gr, nr = source["random"]
    ho, go, no = source["ordered"]
    # Contrast per-feed gradients in the two matched domains. Average their positive
    # curvatures, preserving the effective sample count and the fixed trust radius.
    source["domain_contrast"] = [(hr + ho * (nr / no)) * 0.5, gr - go * (nr / no), nr]
    sizes = v["M"].to_numpy()
    weights = {}
    report = {}
    for arm in ARMS:
        co = []
        report[arm] = []
        for exclude in (-1, 0, 1):
            use = [p for k, p in enumerate(parts) if k != exclude]
            combo = [sum(t[i] for t in use) for i in range(3)]
            src_weight = 0.0
            if arm != "val":
                # Preserve the source/val ratio when only one buyer fold supplies validation labels.
                src_weight = float(
                    (eligible & (folds != exclude)).sum() / eligible.sum()
                )
                combo = [
                    t + src_weight * s for t, s in zip(combo, source[arm], strict=True)
                ]
            w = ridge.fit(combo, DIM, LAMBDA, trust=TRUST)
            co.append(w)
            report[arm].append(
                {
                    "excluded_fold": exclude,
                    "source_factor": src_weight,
                    "active_weight": combo[2],
                    "val_feeds": int((eligible & (folds != exclude)).sum()),
                }
            )
        weights[arm] = np.stack(co)
        forward = a + x @ co[0]
        oof = forward.copy()
        for k in range(2):
            rows = np.repeat(eligible & (folds == k), sizes)
            oof[rows] = a[rows] + x[rows] @ co[k + 1]
        write_array(OUT / f"{arm}-oof.npy", oof)
        write_array(OUT / f"{arm}-temporal.npy", forward)
    np.savez(OUT / "weights.npz", **weights)
    report.update(
        method="pairwise Newton with per-feed NDCG exchange weights",
        dimension=DIM,
        ridge_lambda=LAMBDA,
        fisher_radius=TRUST,
        source_hashes=json.loads((OUT / "tokens.json").read_text()),
        source=source_summary,
    )
    (OUT / "fit.json").write_text(json.dumps(report, indent=2) + "\n")
    del x
    _, raw, xt = ridge.arrays("test", rank_conditional=False)
    for arm in ARMS:
        write_array(OUT / f"{arm}-test.npy", raw + xt @ weights[arm][0])
    print("fitted", ARMS, flush=True)


if __name__ == "__main__":
    run()
