"""Fit low-dimensional listwise corrections on earlier randomized validation feeds."""

import argparse
import json

import numpy as np
import polars as pl
from scipy.optimize import minimize
from avito_ranker.metrics import ndcg_per_feed
from experiments.target_040.validation import FIT_END, TUNE_END
from .competition import CACHE, FLAT, OUT, FEATURES, load


def center(x, sizes):
    start = np.cumsum(sizes) - sizes
    mu = np.repeat(np.add.reduceat(x, start, axis=0) / sizes[:, None], sizes, axis=0)
    variance = np.add.reduceat((x - mu) ** 2, start, axis=0) / sizes[:, None]
    return (
        ((x - mu) / np.repeat(np.sqrt(np.maximum(variance, 0.01)), sizes, axis=0))
        .clip(-6, 6)
        .astype("f4")
    )


def fit(X, anchor, targets, sizes, mask):
    rows = np.repeat(mask, sizes)
    n = sizes[mask]
    offset = n.cumsum() - n
    x = np.ascontiguousarray(X[rows], dtype="f8")
    a = anchor[rows].astype("f8")
    y = targets[rows].astype("f8")
    count = np.add.reduceat(y, offset)
    actual = y / np.repeat(np.maximum(count, 1), n)
    valid = count > 0
    scale = len(n)

    def obj(w):
        logits = a + x @ w
        mx = np.maximum.reduceat(logits, offset)
        z = np.exp(logits - np.repeat(mx, n))
        sums = np.add.reduceat(z, offset)
        objective = (
            -np.dot(logits, actual) + np.sum((np.log(sums) + mx)[valid])
        ) / scale
        grad = x.T @ (z * np.repeat(valid / sums, n) - actual) / scale
        reg = 0.006
        return objective + 0.5 * reg * np.dot(w, w), grad + reg * w

    res = minimize(
        obj,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 50, "ftol": 1.0e-10},
    )
    if not np.isfinite(res.fun):
        raise ValueError(res)
    return res.x


def design(split, anchor):
    tab = pl.read_parquet(FLAT / split / "feeds.parquet")
    n = tab["M"].to_numpy()
    f = np.load(OUT / (split + "-features.npy"))
    raw = np.load(CACHE / anchor / f"fdx-{split}.npy")
    # The anchor logit enters as an offset; its z-score allows a feed-size-neutral correction.
    a = center(raw[:, None], n)[:, 0]
    x = center(f, n)
    return tab, raw, np.column_stack([a, x]).astype("f4")


def metric(tab, y, scores):
    n = tab["M"].to_numpy()
    return ndcg_per_feed(scores, y, n.cumsum() - n, n)


def report(v, control, waves):
    return {
        key: {
            "feeds": int(mask.sum()),
            "ndcg": float(v[mask].mean()),
            "delta": float((v - control)[mask].mean()),
        }
        for key, mask in waves.items()
    }


def run(anchor):
    tab, a, x = design("val", anchor)
    n = tab["M"].to_numpy()
    u = tab["user_id"].to_numpy()
    ids = tab["feed_id"].to_numpy()
    stamp = tab["timestamp"].to_numpy()
    y = load("val", "cand_target")
    base = metric(tab, y, a)
    fit_period = stamp <= FIT_END
    early = (stamp > FIT_END) & (stamp <= TUNE_END)
    late = stamp > TUNE_END
    usetest = pl.read_parquet(FLAT / "test" / "feeds.parquet", columns=["user_id"])[
        "user_id"
    ].to_numpy()
    banned = np.r_[u[~fit_period], usetest]
    fit_pool = fit_period & ~np.isin(u, banned[banned > 0])
    folds = np.where(u > 0, u, ids) % 5
    controls = range(5)
    sets = {"cosine_baseline": list(controls), "competition": list(range(x.shape[1]))}
    waves = {
        "all": np.ones_like(early),
        "early": early,
        "late": late,
        "fit_oof": fit_period,
    }
    outputs = {}
    weights = {}
    reports = {}
    test_params = {}
    for name, cols in sets.items():
        z = x[:, cols]
        correction = np.zeros(len(y), "f4")
        w = fit(z, a, y, n, fit_pool)
        v = (z @ w).astype("f4")
        correction[:] = v
        for k in range(5):
            rows = np.repeat(fit_period & (folds == k), n)
            w_fold = fit(z, a, y, n, fit_pool & (folds != k))
            correction[rows] = z[rows] @ w_fold
        # All choices made only on the early wave. Fit-period forecasts for diagnostics are OOF by buyer.
        screen = {}
        e_rows = np.repeat(early, n)
        ev = tab.filter(pl.Series(early))
        for alpha in (0.0, 0.25, 0.5, 1.0, 1.5):
            screen[alpha] = float(
                metric(ev, y[e_rows], a[e_rows] + alpha * correction[e_rows]).mean()
            )
        alpha = max(screen, key=screen.get)
        out = (a + alpha * correction).astype("f4")
        outputs[name] = out
        weights[name] = w.tolist()
        test_params[name] = (cols, w, alpha)
        reports[name] = {
            "early_screen": screen,
            "selected": alpha,
            "waves": report(metric(tab, y, out), base, waves),
        }
        print(anchor, name, reports[name], flush=True)
    chosen = max(sets, key=lambda s: reports[s]["waves"]["early"]["ndcg"])
    # The run emits a prediction file even when the early selector keeps a zero residual.
    for s in ("val", "test"):
        t = tab if s == "val" else pl.read_parquet(FLAT / s / "feeds.parquet")
        if s == "val":
            score = outputs[chosen]
        else:
            _, raw, xx = design(s, anchor)
            cols, w, alpha = test_params[chosen]
            score = (raw + alpha * (xx[:, cols] @ w)).astype("f4")
        path = OUT / f"{anchor}-{s}.npy"
        np.save(path, score)
        assert score.shape == (int(t["M"].sum()),) and np.isfinite(score).all()
    payload = {
        "anchor": str(CACHE / anchor),
        "order": "reference-inputs/flat/{split}/cand_fidx, cand_item_id; contiguous fidx order",
        "new_train_feeds": 0,
        "fit_period_trainable_feeds": int(fit_pool.sum()),
        "features": list(FEATURES),
        "chosen_on_early": chosen,
        "anchor_ndcg": {k: float(base[m].mean()) for k, m in waves.items()},
        "arms": reports,
        "weights": weights,
    }
    (OUT / f"{anchor}.json").write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("anchor")
    run(p.parse_args().anchor)
