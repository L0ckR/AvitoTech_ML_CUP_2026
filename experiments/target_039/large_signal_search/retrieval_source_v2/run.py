"""Learn which same-category alternative is chosen from measurements of other catalogue groups."""

import json
from pathlib import Path
from scipy import sparse
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.special import expit
import numpy as np
import polars as pl

from .stage import HERE, WORK, CHOICE, CUTOFF, NG_CAT
from ..market.graph import RAW_TRAIN, RAW_VAL, embeddings
from ..choice_expert.evaluate import (
    official_scorer,
    ranked_metrics,
    FIT_END,
    TUNE_END,
    components,
)
from ..balanced_topic_trials.stage import current
from ..organic_choices.evaluate import baselines
from ..cross_category_audience.evaluate import combine

FIELDS = Path("/tmp/avito-entity-choice/refined_07ab2a01a2")
RNG = 884623
WIDTH = 12
VWIDTH = 16


def src_setup():
    with np.load(CHOICE / "train.npz") as z:
        uid, ts, feed, cat, slot, end, mask, target = (
            z[k]
            for k in (
                "uid",
                "timestamp",
                "feed",
                "cat",
                "slot",
                "maxpos",
                "mask",
                "target",
            )
        )
    d = abs(slot.astype("i4") - slot[:, :1].astype("i4"))
    eligible = (cat == cat[:, :1]) & (d <= 8) & mask
    eligible[:, 0] = False
    q = np.flatnonzero(eligible.any(1) & (uid > 0))
    # Each buyer supplies the earliest eligible example in the archive for both chronological splits.
    order = np.lexsort((feed[q], ts[q], uid[q]))
    q = q[order]
    q = q[np.r_[True, np.diff(uid[q]) != 0]]
    # Random selection among eligible candidates purely by feed and column identity.
    r = np.random.default_rng(RNG)
    win = (r.random(eligible.shape, dtype="f4") + 2 * (~eligible)).argmin(1)[q]
    start = np.r_[0, mask.sum(1).cumsum()][q]
    assert np.all(mask == (np.arange(8)[None, :] < mask.sum(1)[:, None]))
    assert target[q, 0].all() and not target[q, win].any()
    fit = ts[q] < CUTOFF
    if fit.sum() > 200000:
        pick = np.sort(
            np.r_[
                r.choice(np.flatnonzero(fit), 200000, replace=False),
                np.flatnonzero(~fit),
            ]
        )
        q, win, start, fit = q[pick], win[pick], start[pick], fit[pick]
    assert not np.intersect1d(uid[q[fit]], uid[q[~fit]]).size
    loc = np.column_stack(
        (
            np.log1p(slot[q, 0]) - np.log1p(slot[q, win]),
            np.log1p(end[q] - slot[q, 0]) - np.log1p(end[q] - slot[q, win]),
        )
    ).astype("f4")
    return q, win, fit, loc, start


def matr(name):
    return tuple(
        sparse.load_npz(WORK / (name + "-" + k + ".npz")) for k in ["measure", "count"]
    )


def make_ctx(q, fit):
    vals, counts = matr("train")
    vv, cc = matr("val")
    assert np.array_equal(vals.indices, counts.indices) and np.array_equal(
        vv.indices, cc.indices
    )

    def strata(c):
        return c.indices * 5 + np.digitize(c.data, [2, 4, 8, 16]).astype("i4")

    vsub, csub = vals[q[fit]], counts[q[fit]]
    width = vals.shape[1]
    sc = strata(csub)
    num = np.bincount(sc, minlength=width * 5)
    mean = np.bincount(sc, weights=vsub.data, minlength=len(num)) / num.clip(1)
    order = np.argsort(sc, kind="stable")
    src = vsub.data[order]
    offs = np.r_[0, num.cumsum()]

    def layout(v, c):
        code = strata(c)
        ri = np.repeat(np.arange(c.shape[0]), np.diff(c.indptr))
        rng = np.random.default_rng(RNG + 71)
        sham = src[
            (offs[code] + (rng.random(len(code)) * num[code]).astype("i8")).clip(
                max=len(src) - 1
            )
        ]
        sham[num[code] == 0] = 0
        scale = 1 / np.sqrt(np.maximum(np.diff(c.indptr), 1)).astype("f4")

        def mat(values):
            return sparse.csr_matrix(
                ((values * scale[ri]).astype("f4"), c.indices, c.indptr), shape=c.shape
            )

        group = 2 * ri + (c.indices >= NG_CAT)
        perm = np.lexsort((rng.random(len(group), dtype="f4"), group))
        assert np.array_equal(group[perm], group)
        return dict(
            supply=mat(np.log1p(c.data)),
            permuted=mat(np.log1p(c.data[perm])),
            presence=mat(np.ones(len(group), "f4")),
            real=mat(v.data - mean[code]),
            sham=mat(sham - mean[code]),
        )

    srcm, valm = layout(vals, counts), layout(vv, cc)
    runs = {}
    rs = np.random.default_rng(RNG)
    fit_sample = rs.choice(q[fit], min(fit.sum(), 70000), replace=False)
    for k in srcm:
        source = {"sham": "real", "permuted": "supply", "presence": "supply"}.get(k, k)
        if source in runs:
            basis = runs[source][0]
        else:
            a = srcm[source][fit_sample]
            cov = (a.T @ a).toarray().astype("f8")
            scale = np.maximum(np.sqrt(cov.diagonal()), 0.9)
            cv = cov / scale[:, None] / scale[None, :]
            _, vec = eigh(cv, subset_by_index=[len(cv) - WIDTH, len(cv) - 1])
            basis = (vec[:, ::-1] / scale[:, None]).astype("f4")
        runs[k] = (
            basis,
            srcm[k] @ basis,
            valm[k] @ basis,
            srcm[k][:, :NG_CAT] @ basis[:NG_CAT],
            valm[k][:, :NG_CAT] @ basis[:NG_CAT],
        )
    return srcm, valm, runs


def spectrum(indices):
    emb = embeddings(RAW_TRAIN)
    x = emb[indices[indices >= 0][:160000]].astype("f4")
    x /= np.linalg.norm(x, axis=1, keepdims=True).clip(1)
    _, vec = eigh(x.T @ x, subset_by_index=[128 - VWIDTH, 127])
    return np.ascontiguousarray(vec[:, ::-1], dtype="f4")


def vec(ix, emb, basis):
    out = np.empty((len(ix), VWIDTH), "f4")
    for start in range(0, len(ix), 10000):
        sl = slice(start, start + 10000)
        sub = ix[sl]
        x = emb[sub.clip(0)].astype("f4")
        x /= np.linalg.norm(x, axis=1, keepdims=True).clip(1)
        out[sl] = x @ basis
        out[sl][sub < 0] = 0
    return out


def packed(name):
    with np.load(FIELDS / (name + ".npz")) as f:
        return f["common"].astype("f4"), f["cat"].astype("i4"), f["entity"]


def get_inputs(rows, cat, group, common, coords, mats, runs, split):
    out = {}
    for k, a in mats.items():
        basis, btrain, bval, ctrain, cval = runs[k]
        full = btrain if split == "train" else bval
        only_cat = ctrain if split == "train" else cval
        # Each channel has a separate list of observed columns; only this row's own two columns are omitted.
        cc = cat
        gc = group + NG_CAT
        other = full[rows].copy()
        unknown = group == 0
        other[unknown] = only_cat[rows[unknown]]
        other -= np.asarray(a[rows, cc]).ravel()[:, None] * basis[cc]
        other -= np.asarray(a[rows, gc]).ravel()[:, None] * basis[gc]
        out[k] = other
    # Log transforms avoid magnitude domination by native offer counts.
    scaled = common.copy()
    for j in [5, 8, 16]:
        scaled[:, j] = np.log1p(np.maximum(0, scaled[:, j]))
    native = np.column_stack((scaled, coords))
    item = np.column_stack((coords, common[:, :5], common[:, 17:19]))
    return native, item, out


def learn(q, win, fit, loc, start, ctx):
    srcm, valm, runs = ctx
    with np.load(CHOICE / "train.npz") as z:
        ix = z["cand_idx"]
    c, cat, group = packed("train")
    basis = spectrum(ix[q[fit], 0])
    emb = embeddings(RAW_TRAIN)
    arms = []
    for j, h in [(np.zeros_like(win), start), (win, start + win)]:
        coords = vec(ix[q, j], emb, basis)
        arms.append(get_inputs(q, cat[h], group[h], c[h], coords, srcm, runs, "train"))
    del c, cat, group, ix
    native = arms[0][0] - arms[1][0]
    item_mu = np.concatenate([a[1][fit] for a in arms]).mean(0)
    i0, i1 = arms[0][1] - item_mu, arms[1][1] - item_mu

    def bilinear(k):
        return (
            arms[0][2][k][:, :, None] * i0[:, None, :]
            - arms[1][2][k][:, :, None] * i1[:, None, :]
        ).reshape(len(q), -1)

    own = np.column_stack((loc, native))
    supply = bilinear("supply")
    params = {}
    src_scores = {}
    for arm in ["own", "supply", "permuted", "presence", "real", "sham"]:
        pieces = [own]
        if arm != "own":
            pieces.append(bilinear(arm) if arm in ("permuted", "presence") else supply)
        if arm in ("real", "sham"):
            pieces.append(bilinear(arm))
        x = np.column_stack(pieces)
        scale = np.sqrt(np.mean(x[fit] ** 2, axis=0)).clip(0.00015)
        tx = np.ascontiguousarray(x[fit] / scale)

        def fun(coef):
            w = coef.astype("f4")
            s = tx @ w
            loss = np.logaddexp(0.0, -s).mean(dtype="f8") + 0.018 * np.sum(coef**2)
            grad = -(tx.T @ expit(-s)).astype("f8") / len(tx) + 0.036 * coef
            return loss, grad

        res = minimize(
            fun,
            np.zeros(tx.shape[1]),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 90, "ftol": 5e-8},
        )
        assert res.success, res.message
        weights = (res.x / scale).astype("f4")
        params[arm] = weights
        src_scores[arm] = dict(
            pairs=int((~fit).sum()),
            acc=float(np.mean((x[~fit] @ weights) > 0)),
            no_position_acc=float(np.mean(x[~fit, 2:] @ weights[2:] > 0)),
            logloss=float(np.logaddexp(0.0, -(x[~fit] @ weights)).mean(dtype="f8")),
        )
        print(arm, src_scores[arm], flush=True)
    c, cat, group = packed("val")
    with np.load(CHOICE / "val.npz") as z:
        ix = z["cand_idx"]
        offs = z["offset"]
        ff = z["feed"]
        items = z["item"]
    coords = vec(ix, embeddings(RAW_VAL), basis)
    row = np.repeat(np.arange(len(ff)), np.diff(offs))
    src_scores["fit_pairs"] = int(fit.sum())
    src_scores["positive_deeper_fraction"] = float(np.mean(loc[:, 0] > 0))
    pred = {k: np.empty(len(row), "f4") for k in params}
    for start in range(0, len(row), 50000):
        sl = slice(start, start + 50000)
        own, ii, other = get_inputs(
            row[sl], cat[sl], group[sl], c[sl], coords[sl], valm, runs, "val"
        )
        ii -= item_mu
        for k, w in params.items():
            width = own.shape[1]
            score = own @ w[2 : 2 + width]
            wd = w[2 + width :]
            ni = ii.shape[1]
            for j, tag in enumerate(
                ["supply", k]
                if k in ("real", "sham")
                else ([k] if k in ("supply", "presence", "permuted") else [])
            ):
                block = wd[j * WIDTH * ni : (j + 1) * WIDTH * ni].reshape(WIDTH, ni)
                score += (other[tag] @ block * ii).sum(1)
            pred[k][sl] = score
    return ff, offs, items, cat, pred, src_scores


def evaluate(ff, offs, ii, cat, pred, src_scores):
    keys, base = current()
    raw, fit, _, _, _ = baselines()
    f, i, y, t = [
        raw[k].to_numpy() for k in ("feed_id", "item_id", "target", "timestamp")
    ]
    assert keys.equals(raw.select("feed_id", "item_id"))
    assert np.array_equal(ff, f[offs[:-1]]) and np.array_equal(ii, i)
    a, n = components(f)
    cid = np.repeat(np.arange(len(ff)), n) * 128 + cat

    def cond(z):
        maximum = np.full(cid.max() + 1, -np.inf)
        np.maximum.at(maximum, cid, z)
        mass = np.bincount(cid, weights=np.exp(z - maximum[cid]))
        return z - maximum[cid] - np.log(mass[cid])

    delta = {
        k: cond(v) - cond(pred["supply"])
        for k, v in pred.items()
        if k in ("real", "sham")
    }
    base_cond = cond(base)
    delta.update(
        {
            k: cond(pred[k]) - cond(pred["own"])
            for k in ("supply", "presence", "permuted")
        }
    )
    all_scores = {"base": base}
    coefs = {}
    for k, d in delta.items():
        ss, coef = combine(base.astype("f8"), [d], y, fit, f)
        coefs[k] = coef
        # Preserve each category's original total score mass on the original logit scale.
        unscaled = ss.astype("f8") / coef["coef"][0]
        all_scores[k] = (base - base_cond + cond(unscaled)).astype("f4")
    audit = {}
    judge = official_scorer()
    for wave, m in [("early", (t > FIT_END) & (t <= TUNE_END)), ("late", t > TUNE_END)]:
        cf, ci, cy, cc = f[m], i[m], y[m], cat[m]
        s, l = components(cf)
        pairs = []
        wps = []
        for a, b in zip(s, l):
            inds = np.arange(a, a + b)
            pos = inds[cy[inds] > 0]
            neg = inds[cy[inds] == 0]
            if not len(pos):
                continue
            ps = np.repeat(pos, len(neg))
            ng = np.tile(neg, len(pos))
            yes = cc[ps] == cc[ng]
            if yes.any():
                pairs.append(np.column_stack((ps[yes], ng[yes])))
                wps.append(np.full(yes.sum(), 1 / yes.sum()))
        pp, nn = np.concatenate(pairs).T
        ww = np.concatenate(wps)

        def accuracy(v):
            gap = v[pp] - v[nn]
            return float(np.average((gap > 0) + 0.5 * (gap == 0), weights=ww))

        rr = {}
        ref, top = ranked_metrics(base[m], cf, ci, cy)
        for k, v in all_scores.items():
            nd, tt = ranked_metrics(v[m], cf, ci, cy)
            off = judge(pl.DataFrame(dict(feed_id=cf, target=cy, score=v[m])))["ndcg"]
            np.testing.assert_allclose(nd.mean(), off, atol=1e-12, rtol=0)
            rr[k] = dict(
                ndcg=off,
                delta=float((nd - ref).mean()),
                same_category_acc=accuracy(v[m]),
                first_fixed=int(((cy[tt] > 0) & (cy[top] == 0)).sum()),
                first_lost=int(((cy[tt] == 0) & (cy[top] > 0)).sum()),
            )
        audit[wave] = dict(
            feeds=len(s),
            pairs=len(pp),
            paired_feeds=len(pairs),
            rankers=rr,
            source_only={k: accuracy(v[m]) for k, v in pred.items()},
        )
    return dict(source=src_scores, coefs=coefs, waves=audit)


def main():
    q, win, fit, loc, start = src_setup()
    ctx = make_ctx(q, fit)
    parts = learn(q, win, fit, loc, start, ctx)
    answer = evaluate(*parts)
    (HERE / "results.json").write_text(
        json.dumps(answer, indent=2, allow_nan=False) + "\n"
    )
    print(answer["waves"], flush=True)


if __name__ == "__main__":
    main()
