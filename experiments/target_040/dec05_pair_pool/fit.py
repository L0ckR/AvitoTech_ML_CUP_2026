"""Fit two convex pairwise pools on identical click/non-click pairs from frozen scores."""

import hashlib
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from ..dec04_readout import ridge
from ..dec05_gradient.select import buyer_fold
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_source_meta.fit import POOL_PENALTY
from ..dec05_source_meta.roster import directory
from ..fdx_pilot.adapt import temporal_split
from ..fdx_pilot.train import write_array

FIRST = directory(False)
OUT = ridge.HOST / "dec05_pair_pool"
ARMS = ("uniform", "delta")
HASHES = {
    "roster.json": "b5b30f9d3891dfd4f8ef35e1fca83032f189c08422fd1afda2f59e8745dafe5e",
    "fit.json": "4e5736beb2d99f3f0bfb58cd059a5060b5a982e91cf60233a678bb7771f5dac9",
    "val-z.npy": "832d9dd6278ef5bc571d29ff37d11ccaaec66ce4540c4e78c5d2c178e8d78547",
    "test-z.npy": "13a13eb34b78f0129129fa1a62ce7e0f20b1904d20d240a8543baf57d33509d9",
    "val-equal.npy": "508b2eab9c4c1a1b97737c0a35dbd7adf26e92cbf700fe90871040dcc0042510",
}


def swaps(pred, y):
    """Exact change when swapping two scores under the organizer's pessimistic ties."""
    hit = np.flatnonzero(y == 1)
    miss = np.flatnonzero(y == 0)
    pos = np.repeat(hit, len(miss))
    neg = np.tile(miss, len(hit))
    if not len(pos):
        return pos, neg, np.zeros(0)
    _, group, counts = np.unique(-pred, return_inverse=True, return_counts=True)
    negatives = np.bincount(group[miss], minlength=len(counts))
    start = counts.cumsum() - counts
    discount = 1.0 / np.log2(2.0 + np.arange(len(pred)))
    ideal = discount[: len(hit)].sum()
    # Losing a click removes the first click in its score group. Gaining a click replaces
    # the last negative in the receiving group. A within-group swap leaves scores intact.
    lost = discount[(start + negatives)[group[pos]]]
    gained = discount[(start + negatives - 1)[group[neg]]]
    delta = np.where(group[pos] == group[neg], 0.0, np.abs(gained - lost) / ideal)
    return pos, neg, delta


def check_swap(s, y, p, n, w, idx):
    size = np.array([len(y)])
    base = ridge.score(size, y, s)[0]
    err = 0.0
    for j in idx:
        sc = s.copy()
        i, k = p[j], n[j]
        sc[i], sc[k] = s[k], s[i]
        measured = abs(ridge.score(size, y, sc)[0] - base)
        err = max(err, abs(measured - w[j]))
    if err > 1e-12:
        raise ValueError(f"Incorrect delta NDCG {err}")
    return err


def pairs(z, reference, y, n):
    n = n.astype("i8")
    off = n.cumsum() - n
    count = np.add.reduceat(y, off, dtype="i8")
    sizes = count * (n - count)
    poff = sizes.cumsum() - sizes
    x = np.empty((sizes.sum(), z.shape[1]), "f4")
    metric = np.empty(sizes.sum(), "f8")
    dummy_s = np.array([3.0, 2.0, 2.0, 1.0, 1.0, 1.0])
    dummy_y = np.array([0, 1, 0, 1, 0, 1])
    pp, nn, delta = swaps(dummy_s, dummy_y)
    err = check_swap(dummy_s, dummy_y, pp, nn, delta, np.arange(len(pp)))
    checked = len(delta)
    ties = 0
    fallback = 0
    for i in np.flatnonzero(sizes):
        tile = slice(off[i], off[i] + n[i])
        dest = slice(poff[i], poff[i] + sizes[i])
        sc, yy = reference[tile], y[tile]
        pos, neg, w = swaps(sc, yy)
        if i % 71 == 0:
            sub = np.unique(np.linspace(0, len(w) - 1, min(3, len(w)), dtype=int))
            err = max(err, check_swap(sc, yy, pos, neg, w, sub))
            checked += len(sub)
        x[dest] = z[off[i] + pos] - z[off[i] + neg]
        ties += int((w == 0).sum())
        total = w.sum()
        if total:
            metric[dest] = w / total
        else:
            metric[dest] = 1.0 / len(w)
            fallback += 1
    g = np.repeat(np.arange(len(n), dtype="i4"), sizes)
    uniform = 1.0 / sizes[g]
    for w in (metric, uniform):
        np.testing.assert_allclose(
            np.bincount(g, weights=w, minlength=len(n)), sizes > 0, rtol=0, atol=2e-10
        )
    return (
        x,
        g,
        {"uniform": uniform, "delta": metric},
        {
            "pairs": len(x),
            "slates": int((sizes > 0).sum()),
            "equal_score_pairs": ties,
            "all_tied_slates": fallback,
            "checked_swaps": checked,
            "max_swap_error": err,
        },
    )


def solve(x, pw, prior):
    weight = pw / pw.sum()

    def fun(w):
        margin = x @ w
        reg = (w - prior) / prior
        loss = weight @ np.logaddexp(0.0, -margin) + 0.5 * POOL_PENALTY * (
            (w - prior) @ reg
        )
        grad = -(weight * expit(-margin)) @ x + POOL_PENALTY * reg
        return loss, grad

    a = minimize(
        fun,
        prior,
        method="SLSQP",
        jac=True,
        bounds=[(1e-6, 1.0)] * len(prior),
        constraints=[
            {
                "type": "eq",
                "fun": lambda w: w.sum() - 1.0,
                "jac": lambda w: np.ones_like(w),
            }
        ],
        options={"ftol": 2e-9, "maxiter": 48},
    )
    if not a.success or abs(a.x.sum() - 1.0) > 1e-7:
        raise ValueError(a.message)
    return a.x.astype("f4")


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    for name, want in HASHES.items():
        if ridge.digest(FIRST / name) != want:
            raise ValueError(f"Different frozen source {name}")
    orig = json.loads((FIRST / "fit.json").read_text())
    v, g, labels, test, _, _, _ = split_data()
    n = v["M"].to_numpy()
    y = labels["target"].to_numpy()
    u, f = (v[k].to_numpy() for k in ("user_id", "feed_id"))
    tu = test["user_id"].to_numpy()
    allow = ~np.isin(u, tu[tu > 0])
    fold = buyer_fold(u, f, 5)
    key = np.where(u > 0, u, -1 - f.astype("i8"))
    _, ids, _ = temporal_split()
    forward = np.isin(np.arange(len(n)), ids)
    z = np.load(FIRST / "val-z.npy", mmap_mode="r")
    ref = np.load(FIRST / "val-equal.npy")
    px, pg, pw, summary = pairs(z, ref, y, n)
    print(summary, flush=True)
    info = {
        "frozen_inputs": HASHES,
        "reference": "equal family-weighted z, frozen before labels",
        "penalty_to_fold_local_positive_pool": POOL_PENALTY,
        "pair_checks": summary,
        "fits": [],
    }
    pred = {a: np.empty(len(y), "f4") for a in ARMS}
    weights = {a: [] for a in ARMS}
    for src in orig["folds"]:
        k = src["fold"]
        keep = forward if k == -1 else allow & (fold != k)
        held = ~forward if k == -1 else fold == k
        digest = hashlib.sha256(np.flatnonzero(keep).astype("<i8")).hexdigest()
        if digest != src["fit_fidx_sha"] or np.intersect1d(key[held], key[keep]).size:
            raise ValueError("Invalid buyer split")
        prior = np.asarray(src["positive"], dtype="f8")
        pp = z @ prior.astype("f4")
        target = np.load(
            FIRST / ("positive-temporal.npy" if k == -1 else "positive-oof.npy")
        )
        np.testing.assert_array_equal(pp[held[g]], target[held[g]])
        pick = keep[pg]
        xx = np.ascontiguousarray(px[pick], dtype="f8")
        rec = {
            "fold": k,
            "train_feeds": int(keep.sum()),
            "train_pairs": len(xx),
            "held_feeds": int(held.sum()),
        }
        for arm in ARMS:
            w = solve(xx, pw[arm][pick], prior)
            p = z @ w
            rec[arm] = w.tolist()
            if k == -1:
                write_array(OUT / f"{arm}-temporal.npy", p)
            else:
                weights[arm].append(w)
                pred[arm][held[g]] = p[held[g]]
        info["fits"].append(rec)
        print("fit", k, int(keep.sum()), len(xx), flush=True)
    test_z = np.load(FIRST / "test-z.npy", mmap_mode="r")
    for arm in ARMS:
        write_array(OUT / f"{arm}-oof.npy", pred[arm])
        write_array(
            OUT / f"{arm}-test.npy",
            test_z @ np.mean(weights[arm], axis=0, dtype="f8").astype("f4"),
        )
    (OUT / "fit.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
