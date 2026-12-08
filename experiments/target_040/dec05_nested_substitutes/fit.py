"""Fit the mass of nests on unseen source queries using the full slate partition and frozen exposure."""

from pathlib import Path
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit
from avito_ranker.data.flatten import read_flat, read_feeds, rows_of_feeds
from ..dec04_readout.ridge import score
from ..dec04_stack import scores
from ..dec05_e125_packed.panel import json_out
from ..dec05_neighbor_gradients.evaluate import entropy
from ..fdx_pilot import blend
from .geometry import OUT, CUTS

RIDGE = 0.0003
NAMES = ("raw", "shuffled", "shuffled_refit", "geometry", "half")


def load_edges(s):
    with np.load(OUT / f"{s}-edges.npz") as data:
        return {k: data[k] for k in data.files}


def axes(e, shuffled):
    return (e["sham_left"], e["sham_right"]) if shuffled else (e["left"], e["right"])


def nest_shift(gap, scale):
    x = gap / scale
    term = np.logaddexp(0.0, -x)
    delta = scale * term - np.logaddexp(0.0, -gap)
    derivative = term + x * expit(-x)
    return delta, derivative


def apply(base, e, params, name):
    if name == "raw":
        return base
    alt = name.startswith("shuffled")
    a, b = axes(e, alt)
    coef = params["shuffled"] if name == "shuffled_refit" else params["geometry"]
    if name == "half":
        coef = [0.5, 0.5]
    scale = np.array(coef)[(e["cos"] >= CUTS[1]).astype("i4")]
    delta, _ = nest_shift(np.abs(base[a].astype("f8") - base[b]), scale)
    v = base.copy()
    v[a] += delta
    v[b] += delta
    return v


def objective(base, offset, y, n, e, role, prob, shuffled):
    off = n.cumsum() - n
    g = np.repeat(np.arange(len(n)), n)
    z = base.astype("f8") + offset
    ex = np.exp(z - np.maximum.reduceat(z, off)[g])
    ex /= np.add.reduceat(ex, off)[g]
    counts = np.add.reduceat(y.astype("i8"), off)
    use = (role == 0) & (counts > 0)
    cell = np.digitize(prob, [0.25, 0.80])
    class_n = np.bincount(cell[use], minlength=3)
    w = use / (3.0 * class_n[cell])
    np.testing.assert_allclose(w.sum(), 1.0)
    a, b = axes(e, shuffled)
    q = e["group"]
    use = use[q]
    a = a[use]
    b = b[use]
    q = q[use]
    band = (e["cos"][use] >= CUTS[1]).astype("i4")
    gap = np.abs(base[a].astype("f8") - base[b])
    mass = ex[a] + ex[b]
    click = (y[a].astype("f8") + y[b]) / counts[q]

    def loss(coef):
        delta, deriv = nest_shift(gap, coef[band])
        den = 1.0 + np.bincount(q, weights=mass * np.expm1(delta), minlength=len(n))
        _w = w[q]
        d = mass * np.exp(delta) / den[q] - click
        value = (
            w @ np.log(den)
            - _w @ (click * delta)
            + 0.5 * RIDGE * np.sum((coef - 1.0) ** 2)
        )
        grad = np.bincount(band, weights=_w * d * deriv, minlength=2) + RIDGE * (
            coef - 1.0
        )
        return value, grad

    init = np.ones(2)
    value, grad = loss(init)
    assert abs(value) < 1e-10
    h = 1e-5
    numeric = np.array(
        [(loss(init + h * i)[0] - loss(init - h * i)[0]) / (2 * h) for i in np.eye(2)]
    )
    np.testing.assert_allclose(numeric, grad, atol=1e-8, rtol=0.0)
    opt = minimize(
        loss,
        init,
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.25, 1.75)] * 2,
        options=dict(ftol=1e-14, gtol=1e-9, maxiter=45),
    )
    assert opt.success, opt.message
    return dict(
        theta=opt.x.tolist(),
        source_balanced_penalized_delta_nll=float(opt.fun),
        gradient_max_abs_error=float(abs(numeric - grad).max()),
        start_gradient=grad.tolist(),
    )


def run():
    if (OUT / "fit.json").exists():
        return
    with np.load(OUT / "source-meta.npz") as data:
        ids, role, random = [data[k] for k in ("ids", "role", "random")]
    t = read_feeds("train")[ids]
    n = t["M"].to_numpy().astype("i8")
    off = n.cumsum() - n
    rr = rows_of_feeds(t["cand_off"].to_numpy(), n)
    y = read_flat("train", "cand_target")[rr]
    item = read_flat("train", "cand_item_id")[rr]
    e = load_edges("source")
    base = np.load(OUT / "source-base.npy")
    pos = np.load(OUT / "source-pos.npy")
    params = {}
    record = {}
    for key in ("geometry", "shuffled"):
        record[key] = objective(base, pos, y, n, e, role, random, key == "shuffled")
        params[key] = record[key]["theta"]
    print("source fit", params, flush=True)
    hold = np.flatnonzero(role == 1)
    nn = n[hold]
    gg = np.repeat(np.arange(len(nn)), nn)
    rows = rows_of_feeds(off[hold], nn)
    th = t[hold]
    u = th["user_id"].to_numpy()
    f = th["feed_id"].to_numpy()
    lab = pl.DataFrame(dict(feed_id=f[gg], item_id=item[rows], target=y[rows]))
    masks = {"all": np.ones(len(nn), bool), "high_random": random[hold] >= 0.8}
    rep = dict(
        params=params,
        fit=record,
        ridge=RIDGE,
        theta_bounds=[0.25, 1.75],
        source_fit_feeds=int((role == 0).sum()),
        independent_source_feeds=len(hold),
        independent_high_random=int(masks["high_random"].sum()),
        metrics={},
        paired={},
    )
    nd = {}
    losses = {}
    for k in NAMES:
        v = apply(base, e, params, k)[rows]
        nd[k] = score(nn, y[rows], v)
        losses[k] = entropy(v + pos[rows], nn, y[rows])
        met, rep["organizer"] = scores.official_report(lab, v, th, gg, masks)
        rep["metrics"][k] = {
            wave: dict(ndcg=met[wave], observed_nll=float(losses[k][m].mean()))
            for wave, m in masks.items()
        }
        for wave, m in masks.items():
            np.testing.assert_allclose(met[wave], nd[k][m].mean(), atol=2e-10, rtol=0)
    for wave, m in masks.items():
        rep["paired"][wave] = {}
        for k in ("raw", "shuffled", "shuffled_refit"):
            diff = (losses["geometry"] - losses[k])[m]
            rep["paired"][wave][k] = dict(
                ndcg=blend.pair(nd["geometry"][m], nd[k][m], u[m], f[m]),
                delta_nll=float(diff.mean()),
                nll_ci95=blend.bootstrap(diff, u[m], f[m], 31331),
            )
    for p in (OUT / "fit.json", Path(__file__).with_name("fit.json")):
        json_out(p, rep)


if __name__ == "__main__":
    run()
