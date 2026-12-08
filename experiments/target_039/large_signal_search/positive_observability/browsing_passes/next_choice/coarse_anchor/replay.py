"""Reconstruct representative selection and both group-conditional tables on independent individual slates."""

import numpy as np
from scipy.special import softmax

from ..data import NA, NO, relations
from .stage import ARCHIVE, OBS, SRC, WORK, Shard, candidate, parts, save, vectors


def main():
    z = dict(np.load(WORK / "val.npz"))
    d = dict(np.load(ARCHIVE))
    base = d["b"]
    ff = d["f"][d["off"][:-1]]
    old = np.load(SRC / "val.npz")
    models = dict(np.load(SRC / "model.npz"))
    bank = vectors("val")
    mm = {
        k: np.load(WORK / (k + "-conditional.npy"), mmap_mode="r")
        for k in ("real", "sham")
    }
    rr = np.random.default_rng(650218)
    sample = np.r_[
        rr.choice(np.flatnonzero(old["valid"]), 48, replace=False),
        rr.choice(np.flatnonzero(~old["valid"]), 48, replace=False),
    ]
    checked = 0
    maxerr = 0
    excl = 0
    for part in parts("val"):
        sh = Shard("val", part)
        for ix in np.flatnonzero(np.isin(sh.feed, ff[sample])):
            j = np.searchsorted(ff, sh.feed[ix])
            a, b = d["off"][j : j + 2]
            sz = b - a
            sl = slice(a, b)
            ids = d["i"][sl]
            ixs = np.argsort(sh.iid[sh.offset[ix] : sh.offset[ix + 1]], kind="stable")
            c = candidate(sh, ix, ixs, bank)
            p = softmax(base[sl].astype("f8"))
            lb = z["membership"][sl]
            kg = int(z["gsize"][j])
            sm = c["u"] @ c["u"].T
            dd = 0.375 * np.clip(1 - sm, 0, 2) + 0.25 * (
                c["cat"][:, None] != c["cat"][None, :]
            )
            np.fill_diagonal(dd, 0)
            mats = {}
            for arm in ("real", "sham"):
                raw = relations(c, np.arange(sz), cosmat=sm)
                v = (
                    np.clip(
                        (raw - models[arm + "_center"][NA + NO :])
                        / models[arm + "_scale"][NA + NO :],
                        -6,
                        6,
                    )
                    @ models[arm + "_coef"][NA + NO :]
                )
                mats[arm] = v
            for k in range(kg):
                members = np.flatnonzero(lb == k)
                assert abs(p[members].sum() - z["mass"][j, k]) < 1e-6
                order = members[
                    np.lexsort(
                        (
                            members,
                            -p[members],
                            dd[np.ix_(members, members)] @ p[members],
                        )
                    )
                ]
                for arm, mat in mats.items():
                    rep = order[0]
                    expected = mat[rep].copy()
                    other = np.arange(sz) != rep
                    expected[rep] = (
                        mat[order[1], rep]
                        if len(order) > 1
                        else (expected[other].mean() if other.any() else 0.0)
                    )
                    err = float(abs(expected - mm[arm][sl, k]).max())
                    maxerr = max(err, maxerr)
            if old["valid"][j]:
                anchor = int(old["seed"][j] - a)
                members = np.flatnonzero((lb == lb[anchor]) & (np.arange(sz) != anchor))
                for nm in ("center", "top", "sham_center"):
                    v = mats["sham" if nm == "sham_center" else "real"]
                    val = z["reveal"][sl, OBS.index(nm)]
                    if len(members) == 0:
                        assert not val.any()
                        continue
                    if nm == "top":
                        order = members[np.lexsort((ids[members], -base[sl][members]))]
                    else:
                        order = members[
                            np.lexsort(
                                (
                                    members,
                                    -p[members],
                                    dd[np.ix_(members, members)] @ p[members],
                                )
                            )
                        ]
                    assert anchor not in order
                    excl += 1
                    rep = order[0]
                    m = np.arange(sz) != rep
                    alt = order[1] if len(order) > 1 else -1
                    selfv = (
                        v[alt, rep]
                        if alt >= 0
                        else v[rep, m & (np.arange(sz) != anchor)].mean()
                        if sz > 2
                        else 0.0
                    )
                    maxerr = max(
                        maxerr,
                        float(abs(val[m] - v[rep, m]).max(initial=0)),
                        float(abs(val[rep] - selfv)),
                    )
            checked += 1
    assert checked == 96 and maxerr < 3e-5
    save(
        "replay",
        {
            "slates": checked,
            "source_anchor_exclusions": excl,
            "max_conditional_score_error": maxerr,
        },
    )


if __name__ == "__main__":
    main()
