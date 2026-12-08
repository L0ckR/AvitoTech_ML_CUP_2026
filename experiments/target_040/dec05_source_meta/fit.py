"""Fit convex log pooling and a Fisher-regularized candidate disagreement correction."""

import argparse
import hashlib
import json

import numpy as np
from scipy.optimize import minimize

from ..dec04_readout import ridge
from ..dec05_gradient.select import buyer_fold
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot.adapt import temporal_split
from ..fdx_pilot.train import write_array
from .roster import directory

POOL_PENALTY = 0.015
RIDGE = 1.5
RADIUS = 0.15


def weights(z, y, n, keep, prior):
    rows = np.repeat(keep, n)
    m = n[keep]
    off = m.cumsum() - m
    g = np.repeat(np.arange(len(m)), m)
    x = np.ascontiguousarray(z[rows], dtype="f8")
    target = y[rows].astype("f8")
    count = np.add.reduceat(target, off)
    target /= np.maximum(1, count)[g]
    valid = count > 0
    scale = 1.0 / max(1, valid.sum())
    target_moments = (target @ x) * scale

    def loss(w):
        # A weighted sum of member log-softmax differs from x @ w by a feed-only
        # constant. The outer log-softmax removes this constant, also for the gradient.
        score = x @ w
        top = np.maximum.reduceat(score, off)
        p = np.exp(score - top[g])
        total = np.add.reduceat(p, off)
        obj = scale * (valid @ (np.log(total) + top)) - target_moments @ w
        p *= (valid / total)[g]
        diff = w - prior
        return (
            obj + POOL_PENALTY * 0.5 * np.sum(diff * diff / prior),
            scale * (p @ x) - target_moments + POOL_PENALTY * diff / prior,
        )

    ans = minimize(
        loss,
        prior,
        jac=True,
        method="SLSQP",
        bounds=[(1e-6, 1.0)] * len(prior),
        constraints=[
            {
                "type": "eq",
                "fun": lambda w: w.sum() - 1.0,
                "jac": lambda w: np.ones_like(w),
            }
        ],
        options={"maxiter": 48, "ftol": 2e-9},
    )
    if not ans.success or abs(ans.x.sum() - 1.0) > 1e-7:
        raise ValueError(f"Convex pool failed: {ans.message}")
    return ans.x.astype("f4")


def main(student=False):
    out = directory(student)
    roster = json.loads((out / "roster.json").read_text())
    prior = np.array(roster["family_prior"])
    z = np.load(out / "val-z.npy", mmap_mode="r")
    x = np.load(out / "val-x.npy", mmap_mode="r")
    v, g, labels, test, _, _, clean = split_data()
    y = labels["target"].to_numpy()
    n = v["M"].to_numpy()
    u, f = v["user_id"].to_numpy(), v["feed_id"].to_numpy()
    tu = test["user_id"].to_numpy()
    eligible = ~np.isin(u, tu[tu > 0])
    key = np.where(u > 0, u, -1 - f.astype("i8"))
    fold = buyer_fold(u, f, 5)
    _, ids, _ = temporal_split()
    forward = np.isin(np.arange(len(n)), ids)
    candidates = {k: np.empty_like(y, dtype="f4") for k in ("positive", "signed")}
    coefs = {"positive": [], "signed": []}
    fit_summary = []
    for k in (-1, 0, 1, 2, 3, 4):
        keep = forward if k == -1 else eligible & (fold != k)
        hold = ~forward if k == -1 else (fold == k)
        if np.intersect1d(key[hold], key[keep]).size:
            raise ValueError("Buyer overlap")
        wp = weights(z, y, n, keep, prior)
        p = z @ wp
        stat = ridge.pair_fisher(x, p, y, n, keep)
        w = ridge.fit(stat, x.shape[1], RIDGE, trust=RADIUS)
        s = p + x @ w
        fit_summary.append(
            {
                "fold": k,
                "fit_feeds": int(keep.sum()),
                "held_feeds": int(hold.sum()),
                "positive": wp.tolist(),
                "signed": w.tolist(),
                "fit_fidx_sha": hashlib.sha256(
                    np.flatnonzero(keep).astype("<i8")
                ).hexdigest(),
            }
        )
        if k == -1:
            write_array(out / "positive-temporal.npy", p)
            write_array(out / "signed-temporal.npy", s)
        else:
            rr = hold[g]
            coefs["positive"].append(wp)
            coefs["signed"].append(w)
            candidates["positive"][rr] = p[rr]
            candidates["signed"][rr] = s[rr]
        print("fit", k, int(keep.sum()), wp.round(3), flush=True)
    for label, values in candidates.items():
        write_array(out / f"{label}-oof.npy", values)
    zt = np.load(out / "test-z.npy", mmap_mode="r")
    xt = np.load(out / "test-x.npy", mmap_mode="r")
    pt = zt @ np.mean(coefs["positive"], axis=0, dtype="f8").astype("f4")
    st = pt + xt @ np.mean(coefs["signed"], axis=0, dtype="f8").astype("f4")
    write_array(out / "positive-test.npy", pt)
    write_array(out / "signed-test.npy", st)
    proof = {
        "roster_sha": ridge.digest(out / "roster.json"),
        "pool_penalty": POOL_PENALTY,
        "signed_ridge": RIDGE,
        "trust_radius": RADIUS,
        "clean_tuning": int(clean.sum()),
        "folds": fit_summary,
    }
    (out / "fit.json").write_text(json.dumps(proof, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--student", action="store_true")
    main(p.parse_args().student)
