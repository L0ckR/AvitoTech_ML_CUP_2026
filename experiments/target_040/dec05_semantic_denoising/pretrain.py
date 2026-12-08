"""Predict later new semantic products from a correlated bag of earlier interests, learned from histories alone."""

from pathlib import Path
import numba as nb
import numpy as np
from scipy.linalg import solve
from scipy.sparse import csr_matrix
from ..dec05_e125_packed.panel import json_out
from ..fdx_pilot import blend
from .corpus import OUT, D, VOC, SEED

NAMES = ("independent", "shuffled", "conditional")
TARGETS = ("new", "feed_open")
RIDGE = 0.20


@nb.njit(cache=True)
def examples(codes, items, opened, starts):
    n = len(codes)
    num = n * len(starts)
    x = np.full((num, 32), -1, np.int16)
    y = np.full((num, 2, 3), -1, np.int16)
    rows = np.empty(num, np.int32)
    wid = np.empty(num, np.int16)
    k = 0
    for i in range(n):
        for start in starts:
            upto = start + 8
            end = min(codes.shape[1], upto + 32)
            if end <= upto + 3 or items[i, upto + 3] < 0:
                continue
            for j in range(upto, end):
                if items[i, j] < 0:
                    break
                x[k, j - upto] = codes[i, j]
            for head in range(2):
                accepted = np.full(3, -1, np.int32)
                take = 0
                for j in range(upto - 1, start - 1, -1):
                    it = items[i, j]
                    if it < 0 or (head == 1 and not opened[i, j]):
                        continue
                    if (accepted == it).any() or (items[i, upto:end] == it).any():
                        continue
                    accepted[take] = it
                    y[k, head, take] = codes[i, j]
                    take += 1
                    if take == 3:
                        break
            if y[k, 0, 0] < 0:
                x[k, :] = -1
                continue
            rows[k] = i
            wid[k] = start
            k += 1
    return x[:k], y[:k], rows[:k], wid[:k]


def encoded(data, past=True):
    good = data >= 0
    row, col = np.where(good)
    val = np.power(0.96, col).astype("f4") if past else np.ones(len(row), "f4")
    z = csr_matrix((val, (row, data[row, col])), shape=(len(data), VOC))
    z.sum_duplicates()
    if past:
        z.data = np.minimum(z.data, 1.5)
    count = np.asarray(z.sum(1)).ravel()
    z.data /= np.repeat(count.clip(0.0001), np.diff(z.indptr))
    return z


def permute(x, ys, origin, windows, head):
    rng = np.random.default_rng(SEED + head)
    cats = x[:, 0] // (D + 1)
    band = np.digitize((x >= 0).sum(1), [8, 16, 24])
    key = (windows.astype("i8") * 64 + cats) * 4 + band
    order = np.lexsort((rng.random(len(x)), key))
    first = np.r_[True, np.diff(key[order]) != 0]
    ix = np.arange(len(key))
    f = np.maximum.accumulate(np.where(first, ix, 0))
    last = np.r_[first[1:], True]
    k = ix + 1
    k[last] = f[last]
    p = np.empty(len(x), "i4")
    p[order] = order[k]
    np.testing.assert_array_equal(key[p], key)
    return ys[p], float((origin != origin[p]).mean())


def learn(x, y, rows, wid):
    rep = {}
    mat = {}
    for k, target in enumerate(TARGETS):
        m = y[:, k, 0] >= 0
        xx = x[m]
        yy = y[m, k]
        X = encoded(xx)
        Y = encoded(yy, False)
        sh, changed = permute(xx, yy, rows[m], wid[m], k)
        Ys = encoded(sh, False)
        n = X.shape[0]
        mu = np.asarray(X.mean(0)).ravel().astype("f8")
        prior = np.asarray(Y.mean(0)).ravel().astype("f8")
        gram = (X.T @ X).toarray().astype("f8") - n * np.outer(mu, mu)
        var = np.diag(gram).copy()
        positive = var[var > 1]
        ridge = max(0.1, RIDGE * np.median(positive))
        gram.flat[:: VOC + 1] += ridge
        c = (X.T @ Y).toarray().astype("f8") - n * np.outer(mu, prior)
        s = (X.T @ Ys).toarray().astype("f8") - n * np.outer(mu, prior)
        coef = {
            "independent": c / (var + ridge)[:, None],
            "conditional": solve(gram, c, assume_a="pos", check_finite=False),
            "shuffled": solve(gram, s, assume_a="pos", check_finite=False),
        }
        for name, val in coef.items():
            mat[f"{target}_{name}"] = val.astype("f4")
            mat[f"{target}_{name}_bias"] = (prior - mu @ val).astype("f4")
        mat[target + "_prior"] = prior.astype("f4")
        rep[target] = dict(
            examples=n,
            events=int((yy >= 0).sum()),
            shuffled_different_buyer=changed,
            ridge=float(ridge),
            active=int((var > 1).sum()),
            mean_stored_history=int((xx >= 0).sum(1).mean()),
        )
    np.savez(OUT / "maps.npz", **mat)
    return rep, mat


def hidden(code, item, opened, ids, tab, mat, novel=False):
    x, y, f, _ = examples(code[ids], item[ids], opened[ids], np.array([0]))
    r = {}
    rng = np.random.default_rng(SEED + 51)
    for k, target in enumerate(TARGETS):
        use = y[:, k, 0] >= 0
        if novel:
            use &= ~(x == y[:, k, :1]).any(axis=1)
        true = y[use, k, 0].astype("i4")
        ff = f[use]
        X = encoded(x[use])
        cat = true // (D + 1)
        competitors = cat[:, None] * (D + 1) + np.arange(D + 1)
        available = mat[target + "_prior"][competitors] > 1.0e-7
        valid = available[np.arange(len(true)), true % (D + 1)] & (available.sum(1) > 1)
        tie = rng.random((len(true), D + 1)) * 1e-10
        pooled = {"marginal": mat[target + "_prior"][competitors].copy()}
        rec = {}
        for name in NAMES:
            score = np.empty((len(true), D + 1), "f4")
            for start in range(0, len(true), 512):
                sl = slice(start, start + 512)
                p = (
                    X[sl] @ mat[target + "_" + name]
                    + mat[target + "_" + name + "_bias"]
                )
                score[sl] = np.take_along_axis(p, competitors[sl], axis=1)
            pooled[name] = score
        mrr = {}
        for name, p in pooled.items():
            p = p.astype("f8") + tie
            p[~available] = -np.inf
            hit = p[np.arange(len(true)), true % (D + 1)]
            rank = 1 + (p > hit[:, None]).sum(1)
            mrr[name] = 1.0 / rank[valid]
            rec[name] = dict(
                mrr=float(mrr[name].mean()), top1=float((rank[valid] == 1).mean())
            )
        selected = ids[ff[valid]]
        u = tab["user_id"].to_numpy()[selected]
        fid = tab["feed_id"].to_numpy()[selected]
        r[target] = dict(
            examples=len(selected),
            same_category_codes=D + 1,
            methods=rec,
            paired_mrr={},
        )
        for other in ("independent", "shuffled", "marginal"):
            delta = mrr["conditional"] - mrr[other]
            r[target]["paired_mrr"][other] = dict(
                delta=float(delta.mean()), ci95=blend.bootstrap(delta, u, fid, 11931)
            )
    return r


def run():
    if (OUT / "pretrain.json").exists():
        return
    from avito_ranker.data.flatten import read_feeds

    with np.load(OUT / "donors-history.npz") as v:
        x, y, row, w = examples(v["code"], v["item"], v["open"], np.array([0, 24, 48]))
    rep = dict(
        corpus="only past pre-display source histories", pretrain={}, examples=len(x)
    )
    rep["pretrain"], mat = learn(x, y, row, w)
    del x, y
    with np.load(OUT / "roster.npz") as z:
        ids = z["source"]
        hold = np.flatnonzero(~z["fit"])
        t = read_feeds("train")[ids]
    with np.load(OUT / "source-history.npz") as v:
        rep["hidden_source"] = hidden(v["code"], v["item"], v["open"], hold, t, mat)
    print("hidden validation", rep["hidden_source"], flush=True)
    for p in (OUT / "pretrain.json", Path(__file__).with_name("pretrain.json")):
        json_out(p, rep)


if __name__ == "__main__":
    run()
