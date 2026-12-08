"""Convex pairwise corrections on the identical buyer split; source baseline remains frozen."""

from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from ...reweighted.fit import VAL, project
from .data import ARMS, WORK, write

BASE = Path("/tmp/avito-positive-observability-reweighted/weights.npz")
PENALTY = 0.15


def design(raw, cat, w):
    shape = cat.shape
    dense = project(
        raw.reshape(-1, raw.shape[-1]), w["mean"], w["sd"], w["projection"]
    ).reshape(*shape, -1)
    cat = np.eye(128, dtype="f4")[cat.astype("i4")]
    return np.concatenate([dense, cat], axis=-1)


def margin(x, pos):
    left = (pos[..., 2] - pos[..., 1]) / (pos[..., 2] - pos[..., 0])
    if x.ndim == pos.ndim + 1:
        return (
            left[..., None] * x[..., 0, :]
            + (1 - left[..., None]) * x[..., 2, :]
            - x[..., 1, :]
        )
    return left * x[..., 0] + (1 - left) * x[..., 2] - x[..., 1]


def train(X, base, weight, n):
    def loss(v):
        score = base + X @ v
        return float(
            np.logaddexp(0.0, -score) @ weight / n + 0.5 * PENALTY * (v @ v)
        ), X.T @ (-weight * expit(-score)) / n + PENALTY * v

    res = minimize(
        loss,
        np.zeros(X.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-14, "gtol": 1e-8, "maxiter": 300},
    )
    assert res.success and np.max(abs(res.jac)) < 1e-6
    return res.x, {
        "n": n,
        "steps": res.nit,
        "objective": float(res.fun),
        "gradient_inf": float(np.max(abs(res.jac))),
    }


def result(pred, base, select, pos):
    if not select.any():
        return {"rows": 0}
    new = pred[select]
    old = base[select]
    p = pos[select]
    nm = margin(new, p)
    om = margin(old, p)
    n2 = new[:, [0, 2]] > new[:, 1, None]
    o2 = old[:, [0, 2]] > old[:, 1, None]
    return {
        "rows": len(nm),
        "base_interp_acc": float(np.mean((om > 0) + 0.5 * (om == 0))),
        "interp_acc": float(np.mean((nm > 0) + 0.5 * (nm == 0))),
        "base_nll": float(np.logaddexp(0.0, -om).mean()),
        "nll": float(np.logaddexp(0.0, -nm).mean()),
        "intervals_fixed": int(((om <= 0) & (nm > 0)).sum()),
        "intervals_harmed": int(((om > 0) & (nm <= 0)).sum()),
        "base_pair_acc": float(o2.mean()),
        "pair_acc": float(n2.mean()),
        "pairs_fixed": int((~o2 & n2).sum()),
        "pairs_harmed": int((o2 & ~n2).sum()),
    }


def main():
    assert (WORK / "staged.txt").exists()
    raw = np.load(WORK / "X.npy", mmap_mode="r")
    d = dict(np.load(WORK / "roster.npz"))
    cat = d["cat"]
    pos = d["pos"]
    meta = d["meta"]
    slots = d["slots"]
    diff = (slots[:, 0] != slots[:, 1]).any(axis=1)
    fit = meta[:, 6] == 1
    hold = meta[:, 6] == 2
    width = np.searchsorted([8, 16, 32, 64, 120], pos[:, :, 2] - pos[:, :, 0])
    depth = np.searchsorted([10, 30, 60, 120], pos[:, :, 1])
    samecat = (cat == cat[:, :, :1]).all(2)
    geometric = (
        diff
        & (width == width[:, :1]).all(1)
        & (depth == depth[:, :1]).all(1)
        & (samecat == samecat[:, :1]).all(1)
    )
    w0 = dict(np.load(BASE))
    dim = len(w0["mean"]) + 10 + w0["projection"].shape[1] + 128
    wb = w0["theta"][:dim, 0]
    D = np.empty((len(raw), 4, dim), "f4")
    signal = np.empty((len(raw), 4, 3), "f8")
    for a in range(0, len(raw), 8192):
        sl = slice(a, a + 8192)
        x = design(raw[sl], cat[sl], w0)
        D[sl] = margin(x, pos[sl])
        signal[sl] = x.astype("f8") @ wb
    val_x = np.load(VAL / "val-X.npy", mmap_mode="r")
    val_cat = np.load(VAL / "val-cat.npy", mmap_mode="r")
    report = {}
    for group, mask in [
        ("all", np.ones(len(raw), bool)),
        ("different", diff),
        ("strict", meta[:, 7] > 0),
        ("geometric", geometric),
    ]:
        ix = np.flatnonzero(fit & mask)
        assert len(ix) > 10
        theta = []
        stats = {}
        for j, arm in enumerate(ARMS):
            out, stats[arm] = train(
                D[ix, j].astype("f8"),
                margin(signal[ix, j], pos[ix, j]),
                np.ones(len(ix)),
                len(ix),
            )
            theta.append(out)
        co = np.column_stack(theta)
        weights = WORK / f"{group}-weights.npy"
        np.save(weights, co)
        deltas = np.empty((len(raw), 4, 3, 4), "f8")
        for a in range(0, len(raw), 8192):
            sl = slice(a, a + 8192)
            x = design(raw[sl], cat[sl], w0)
            deltas[sl] = x.astype("f8") @ co
        np.save(WORK / f"{group}-source-delta.npy", deltas)
        val_pred = np.empty((len(val_x), len(ARMS)), "f8")
        for a in range(0, len(val_x), 16384):
            sl = slice(a, a + 16384)
            val_pred[sl] = design(val_x[sl], val_cat[sl], w0).astype("f8") @ co
        np.save(WORK / f"{group}-val-delta.npy", val_pred)
        tests = {}
        for tag, scope in [
            ("all", hold),
            ("strict", hold & (meta[:, 7] > 0)),
            ("different", hold & diff),
            ("geometric", hold & geometric),
            ("two_positives", hold & (meta[:, 8] == 2)),
            ("three_plus", hold & (meta[:, 8] >= 3)),
            ("strict_different", hold & (meta[:, 7] > 0) & diff),
            ("one_hour", hold & (meta[:, 5] <= 3600)),
        ]:
            tests[tag] = {
                arm: result(
                    signal[:, 0] + deltas[:, 0, :, j], signal[:, 0], scope, pos[:, 0]
                )
                for j, arm in enumerate(ARMS)
            }
        report[group] = {"fit": stats, "held_real_intervals": tests}
        print(group, len(ix), tests["all"], flush=True)
    write("source-results", report)


if __name__ == "__main__":
    main()
