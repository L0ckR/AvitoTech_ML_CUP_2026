"""Learn cross-view factors from two different sets of exact IDs for each historical buyer."""

import numpy as np
from .stage import WORK, COHORT, hash64, matrix, read, save


def normalize(v):
    sd = np.linalg.norm(v, axis=1)
    return v / np.maximum(sd[:, None], 1e-8)


def subset(x, cols, learn):
    x = x[:, cols].tocsr()
    count = np.bincount(x[learn].indices, minlength=x.shape[1])
    weights = np.where(count >= 3, (5 + count) ** -0.25, 0).astype("f4")
    x.data *= weights[x.indices]
    x.eliminate_zeros()
    return normalize_sparse(x), weights


def normalize_sparse(x):
    sq = x.copy()
    sq.data **= 2
    den = np.sqrt(np.asarray(sq.sum(axis=1)).ravel()).clip(1e-8)
    x.data /= np.repeat(den, np.diff(x.indptr))
    return x


def permute(cells, rng):
    rows = np.lexsort((rng.random(len(cells[0])), *cells))
    starts = np.r_[
        0,
        np.flatnonzero(
            np.logical_or.reduce([z[rows[1:]] != z[rows[:-1]] for z in cells])
        )
        + 1,
    ]
    ends = np.r_[starts[1:], len(rows)]
    other = np.roll(rows, -1)
    other[ends - 1] = rows[starts]
    out = np.empty(len(rows), "i4")
    out[rows] = other
    return out


def forward(h, s, coef):
    h = normalize(np.asarray(h @ coef["left"], "f4"))
    s = normalize(np.asarray(s @ coef["right"], "f4"))
    active_h = np.any(h != 0, axis=1)
    active_s = np.any(s != 0, axis=1)
    residual = normalize(h - (s @ coef["transfer"] + coef["bias"]))
    residual[~(active_h & active_s)] = 0
    return h, s, residual


def project_raw(h, s, coeff):
    prepared = []
    for x, k in ((h, "hweight"), (s, "sweight")):
        x = x[:, coeff["cols"]].tocsr()
        x.data *= coeff[k][x.indices]
        x.eliminate_zeros()
        prepared.append(normalize_sparse(x))
    return forward(*prepared, coeff)


def fit(half, ds, sh, train, check, uid, dom, rng):
    words = read(WORK, "words")
    cols = np.flatnonzero((hash64(words) & 1) == half)
    h, hw = subset(ds, cols, train)
    s, sw = subset(sh, cols, train)
    x, y = h[train], s[train]
    mx = np.asarray(x.mean(axis=0)).ravel()
    my = np.asarray(y.mean(axis=0)).ravel()

    def product(a, b, ma, mb, v):
        t = b @ v - (mb @ v)
        return a.T @ t - ma[:, None] * t.sum(axis=0)

    v = rng.standard_normal((len(cols), 24), dtype="f4")
    for _ in range(3):
        q = np.linalg.qr(product(x, y, mx, my, v), mode="reduced")[0]
        v = np.linalg.qr(product(y, x, my, mx, q), mode="reduced")[0]
    small = product(y, x, my, mx, q)
    r, sv, lt = np.linalg.svd(small, full_matrices=False)
    left = (q @ lt.T[:, :16]).astype("f4")
    right = r[:, :16].copy()
    hfit = normalize(x @ left)
    sfit = normalize(y @ right)
    active = hfit.any(1) & sfit.any(1)
    mu = hfit[active].mean(0)
    ms = sfit[active].mean(0)
    xx = sfit[active] - ms
    yy = hfit[active] - mu
    beta = np.linalg.solve(xx.T @ xx + np.eye(16) * 20, xx.T @ yy).astype("f4")
    coeff = dict(
        cols=cols,
        hweight=hw,
        sweight=sw,
        left=left,
        right=right,
        transfer=beta,
        bias=(mu - ms @ beta).astype("f4"),
    )
    np.savez(WORK / f"factors-{half}.npz", **coeff)
    hh, ss, res = forward(h, s, coeff)
    cells = (
        dom,
        np.floor(np.log2(1 + np.diff(h.indptr))).astype("i1"),
        np.floor(np.log2(1 + np.diff(s.indptr))).astype("i1"),
    )
    mix = permute(cells, rng)
    assert all(np.array_equal(key, key[mix]) for key in cells)
    assert not np.intersect1d(uid[train], uid[check]).size
    okay = check[hh[check].any(axis=1) & ss[check].any(axis=1)]
    alt = okay[permute(tuple(z[okay] for z in cells), rng)]
    hit = (hh[okay] * ss[okay]).sum(1)
    fake = (hh[alt] * ss[okay]).sum(1)
    np.save(WORK / f"sham-{half}.npy", mix)
    for k, arr in (("hist", hh), ("res", res)):
        np.save(WORK / f"{k}-{half}.npy", arr.astype("f4"))
    return dict(
        anchors=len(cols),
        fit=len(train),
        fit_both=int(active.sum()),
        held=len(check),
        held_both=len(okay),
        singular_values=sv[:16].tolist(),
        real_dot=float(hit.mean()),
        shuffled_dot=float(fake.mean()),
        correct=int((hit > fake).sum()),
        ties=int((hit == fake).sum()),
        moved=int((mix != np.arange(len(mix))).sum()),
    )


def main():
    uid = read(COHORT, "source-uid")
    dom = read(WORK, "train-dom")
    order = np.argsort(hash64(uid.astype("u8") + 971533), kind="stable")
    learn = order[:131072]
    check = order[131072:163840]
    h = matrix("train", "demand")
    s = matrix("train", "shown")
    report = {}
    for part in (0, 1):
        report[part] = fit(
            part, h, s, learn, check, uid, dom, np.random.default_rng(76139 + part)
        )
        print(
            part,
            report[part]["real_dot"],
            report[part]["shuffled_dot"],
            report[part]["held_both"],
            flush=True,
        )
    save("factors", report)


if __name__ == "__main__":
    main()
