"""Orthogonal within-pair conditional choice, keeping each nest's complete original mass."""

from pathlib import Path
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit
from avito_ranker.data.flatten import read_flat, read_feeds, rows_of_feeds
from ..dec04_readout.ridge import score, zscore
from ..dec04_stack import scores
from ..dec05_e125_packed.panel import json_out
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_neighbor_gradients.evaluate import entropy
from ..dec05_student_stale_category.infer import OUT as ANCHOR
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .geometry import OUT, PROFILE, CUTS
from .fit import RIDGE, axes, load_edges


def train(base, pos, y, n, role, prob, e, sham):
    nclick = np.add.reduceat(y.astype("i8"), n.cumsum() - n)
    cls = np.digitize(prob, [0.25, 0.80])
    mask = (role == 0) & (nclick > 0)
    cls_counts = np.bincount(cls[mask], minlength=3)
    a, b = axes(e, sham)
    q = e["group"]
    selected = mask[q] & ((y[a] > 0) | (y[b] > 0))
    a = a[selected]
    b = b[selected]
    q = q[selected]
    w = 1 / (3 * cls_counts[cls[q]] * nclick[q])
    band = (e["cos"][selected] >= CUTS[1]).astype("i4")
    d = base[a].astype("f8") - base[b]
    p = pos[a].astype("f8") - pos[b]
    ya = y[a].astype("f8")
    tot = ya + y[b]
    w /= w @ tot

    def obj(param):
        x = param[band] * d + p
        res = expit(x) * tot - ya
        v = w @ (tot * np.logaddexp(0, x) - ya * x)
        g = np.bincount(band, weights=w * res * d, minlength=2)
        return v + 0.5 * RIDGE * np.sum((param - 1) ** 2), g + RIDGE * (param - 1)

    init = np.ones(2)
    v, g = obj(init)
    h = 1e-5
    gn = np.array(
        [
            (obj(init + h * idx)[0] - obj(init - h * idx)[0]) / (2 * h)
            for idx in np.eye(2)
        ]
    )
    np.testing.assert_allclose(gn, g, rtol=0, atol=1.0e-8)
    fit = minimize(
        obj,
        init,
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.25, 2.5)] * 2,
        options=dict(ftol=1.0e-14, gtol=1.0e-9, maxiter=45),
    )
    assert fit.success, fit.message
    return dict(
        slope=fit.x.tolist(),
        source_fitting_positive_pairs=len(a),
        balanced_conditional_nll=float(v),
        after=float(fit.fun),
        max_deriv_error=float(abs(g - gn).max()),
    )


def predict(base, e, params, tag):
    if tag == "raw":
        return base
    alt = tag.startswith("shuffled")
    a, b = axes(e, alt)
    coef = params["shuffled" if tag == "shuffled_refit" else "geometry"]["slope"]
    sl = np.asarray(coef)[(e["cos"] >= CUTS[1]).astype("i4")]
    gap = (base[a].astype("f8") - base[b]) * sl
    j = np.logaddexp(base[a].astype("f8"), base[b])
    out = base.copy()
    out[a] = j - np.logaddexp(0.0, -gap)
    out[b] = j - np.logaddexp(0.0, gap)
    np.testing.assert_allclose(
        j, np.logaddexp(out[a].astype("f8"), out[b]), rtol=0, atol=3.0e-7
    )
    return out


def conditional_nll(base, offset, target, n, e, tag):
    a, b = axes(e, tag.startswith("shuffled"))
    t = target[a].astype("f8") + target[b]
    q = e["group"]
    gap = base[a].astype("f8") - base[b]
    if offset is not None:
        gap += offset[a].astype("f8") - offset[b]
    pos = target[a]
    ll = np.logaddexp(0.0, gap) * t - pos * gap
    count = np.bincount(q, weights=t, minlength=len(n))
    num = np.bincount(q, weights=ll, minlength=len(n))
    return np.divide(num, count, out=np.zeros_like(num), where=count > 0), count > 0


def run():
    if (OUT / "conditional.json").exists():
        return
    with np.load(OUT / "source-meta.npz") as data:
        ids, role, prob = [data[k] for k in ("ids", "role", "random")]
    src = read_feeds("train")[ids]
    ns = src["M"].to_numpy().astype("i8")
    src_base = np.load(OUT / "source-base.npy")
    pos = np.load(OUT / "source-pos.npy")
    es = load_edges("source")
    rr = rows_of_feeds(src["cand_off"].to_numpy(), ns)
    ys = read_flat("train", "cand_target")[rr]
    params = {
        k: train(src_base, pos, ys, ns, role, prob, es, k == "shuffled")
        for k in ("geometry", "shuffled")
    }
    rep = dict(
        params=params,
        ridge=RIDGE,
        mode="fixed inclusive mass, conditional direction learned only on earlier 42,429 source buyers",
        metrics={},
        paired={},
        submission={},
    )
    pred = {
        k: predict(src_base, es, params, k)
        for k in ("raw", "geometry", "shuffled", "shuffled_refit")
    }
    hf = np.flatnonzero(role == 1)
    nh = ns[hf]
    off = ns.cumsum() - ns
    h = rows_of_feeds(off[hf], nh)
    th = src[hf]
    gh = np.repeat(np.arange(len(nh)), nh)
    uf = th["user_id"].to_numpy()
    ff = th["feed_id"].to_numpy()
    lab = pl.DataFrame(
        dict(
            feed_id=ff[gh],
            item_id=read_flat("train", "cand_item_id")[rr[h]],
            target=ys[h],
        )
    )
    rep["metrics"]["source"] = {}
    per = {}
    for key, arr in pred.items():
        metr, _ = scores.official_report(
            lab, arr[h], th, gh, {"all": np.ones(len(nh), bool)}
        )
        pv = score(nh, ys[h], arr[h])
        per[key] = pv
        np.testing.assert_allclose(pv.mean(), metr["all"], rtol=0, atol=2e-10)
        ll, incl = conditional_nll(arr, pos, ys, ns, es, key)
        m = incl & (role == 1)
        rep["metrics"]["source"][key] = dict(
            ndcg=metr["all"],
            nll=float(entropy(arr[h] + pos[h], nh, ys[h]).mean()),
            pair_conditional_nll=float(ll[m].mean()),
            pair_conditional_feeds=int(m.sum()),
        )
    rep["paired"]["source"] = {
        k: blend.pair(per["geometry"], per[k], uf, ff)
        for k in ("raw", "shuffled", "shuffled_refit")
    }
    v, g, lab, t, keys, ws, _ = split_data()
    y = lab["target"].to_numpy()
    uid = v["user_id"].to_numpy()
    fid = v["feed_id"].to_numpy()
    del pred, per, rr
    for s, tab in [("val", v), ("test", t)]:
        n = tab["M"].to_numpy().astype("i8")
        native = np.load(PROFILE / f"native-{s}.npy")
        e = load_edges(s)
        own = {
            k: predict(native, e, params, k)
            for k in ("raw", "geometry", "shuffled", "shuffled_refit")
        }
        z = zscore(native, n)
        for stage in ("oof", "temporal") if s == "val" else ("test",):
            anch = np.load(ANCHOR / f"stochastic-skip-{stage}.npy")
            direct = {k: predict(anch, e, params, k) for k in own}
            fix = {k: anch + 0.125 * (zscore(vec, n) - z) for k, vec in own.items()}
            if stage == "test":
                for name, sc in [("direct", direct), ("fixed", fix)]:
                    write_array(OUT / f"conditional-{name}-{stage}.npy", sc["geometry"])
                    rep["submission"][name] = blend.serialize_submission(
                        OUT / f"nested-conditional-{name}.parquet",
                        sc["geometry"],
                        keys,
                        blend.TEMPLATE,
                    )
                continue
            m = ws["all" if stage == "oof" else "late"]
            rep["metrics"][stage] = {}
            rep["paired"][stage] = {}
            for name, sc in [("native", own), ("direct", direct), ("fixed", fix)]:
                pv = {}
                rep["metrics"][stage][name] = {}
                write_array(OUT / f"conditional-{name}-{stage}.npy", sc["geometry"])
                for key, arr in sc.items():
                    met, rep["organizer"] = scores.official_report(
                        lab, arr, v, g, {"wave": m}
                    )
                    pv[key] = score(n, y, arr)[m]
                    ll, ok = conditional_nll(arr, None, y, n, e, key)
                    np.testing.assert_allclose(
                        pv[key].mean(), met["wave"], atol=2e-10, rtol=0
                    )
                    rep["metrics"][stage][name][key] = dict(
                        ndcg=met["wave"],
                        nll=float(entropy(arr, n, y)[m].mean()),
                        pair_conditional_nll=float(ll[m & ok].mean()),
                        pair_conditional_feeds=int((m & ok).sum()),
                    )
                rep["paired"][stage][name] = {
                    k: blend.pair(pv["geometry"], pv[k], uid[m], fid[m])
                    for k in ("raw", "shuffled", "shuffled_refit")
                }
    for p in (OUT / "conditional.json", Path(__file__).with_name("conditional.json")):
        json_out(p, rep)


if __name__ == "__main__":
    run()
