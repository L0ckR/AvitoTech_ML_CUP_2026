"""Build same-slate nearest-neighbour graph and independently store released frozen conditional densities."""

import ctypes
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.special import softmax

from ..anchor_prior.priors import HERE as PRIOR_CODE
from ..coarse_anchor.stage import WORK as COARSE
from ..data import ARCHIVE, Shard, candidate, parts, vectors
from ..data import WORK as SRC
from ..infer import NC, replacements

HERE = Path(__file__).resolve().parent
WORK = SRC / "neighborhood-anchor"


def save(k, v):
    (HERE / (k + ".json")).write_text(
        json.dumps(v, indent=2, allow_nan=False, default=lambda x: x.item()) + "\n"
    )


def nearest(sim, group, valid):
    n = len(group)
    allow = (
        (group[:, None] == group[None, :])
        & valid[:, None]
        & valid[None, :]
        & (~np.eye(n, dtype=bool))
    )
    clean = np.where(allow, sim, -2.0)
    into = clean.argmax(1)
    cs = clean[np.arange(n), into]
    into[cs < 0.90] = -1
    return into, cs, allow & (sim >= 0.90)


def main():
    WORK.mkdir(exist_ok=True)
    lib = WORK / "cond.so"
    subprocess.run(
        [
            "g++",
            "-O3",
            "-march=native",
            "-std=c++17",
            "-fPIC",
            "-shared",
            str(PRIOR_CODE / "conditional.cpp"),
            "-o",
            str(lib),
        ],
        check=True,
    )
    decoder = ctypes.CDLL(str(lib)).conditional
    decoder.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 11
    decoder.restype = None
    d = dict(np.load(ARCHIVE))
    off = d["off"]
    sz = np.diff(off)
    nf = len(sz)
    f, i, b = (d[k] for k in "fib")
    keys = f[off[:-1]]
    cg = np.load(COARSE / "val.npz")["membership"]
    ref = np.load(SRC / "val.npz")
    anchor = ref["seed"]
    validA = ref["valid"]
    pars = np.load(SRC / "model.npz")
    params = [
        np.ascontiguousarray(
            np.stack([pars[a + "_" + k][NC:] for a in ("real", "sham")]), dtype="f4"
        )
        for k in ("center", "scale", "coef")
    ]
    native = dict(np.load(SRC / "all-val.npz"))
    bank = vectors("val")
    sq = np.r_[0, (sz.astype("i8") ** 2).cumsum()]
    data = np.lib.format.open_memmap(
        WORK / "likelihood.npy", mode="w+", shape=(int(sq[-1]), 2), dtype="f4"
    )
    neighbor = np.full(len(b), -1, "i4")
    nearA = np.zeros(len(b), bool)
    rad = np.zeros(len(b), "f4")
    statistics = np.zeros((len(b), 13), "f4")
    category = np.zeros(len(b), "i2")
    shuff = np.zeros(len(b), "i4")
    prob = np.zeros(len(b), "f8")
    incoming = np.zeros(len(b), "f8")
    err = 0.0
    for part in parts("val"):
        sh = Shard("val", part)
        for g, feed in enumerate(sh.feed):
            j = np.searchsorted(keys, feed)
            a, e = off[j : j + 2]
            sl = slice(a, e)
            nn = e - a
            ids = i[sl]
            p = softmax(b[sl].astype("f8"))
            prob[sl] = p
            slots = np.argsort(sh.iid[sh.offset[g] : sh.offset[g + 1]], kind="stable")
            np.testing.assert_array_equal(ids, sh.iid[sh.offset[g] + slots])
            c = candidate(sh, g, slots, bank)
            category[sl] = c["cat"]
            group = cg[sl]
            sim = c["u"] @ c["u"].T
            dest, cs, near = nearest(sim, group, np.any(c["u"] != 0, axis=1))
            mask = dest >= 0
            neighbor[sl] = np.where(mask, a + dest, -1)
            rad[sl] = np.maximum(cs, 0)
            if validA[j]:
                nearA[sl] = near[anchor[j] - a]
            mass = np.bincount(dest[mask], weights=p[mask], minlength=nn)
            incoming[sl] = mass
            cnt = np.bincount(dest[mask], minlength=nn)
            hi = np.zeros(nn)
            best = np.zeros(nn)
            np.maximum.at(hi, dest[mask], p[mask])
            np.maximum.at(best, dest[mask], cs[mask])
            csum = (near * p[None, :]).sum(1)

            def avg(field, dest=dest, mask=mask, p=p, nn=nn, mass=mass):
                v = np.bincount(dest[mask], weights=field[mask] * p[mask], minlength=nn)
                return np.divide(v, mass, out=np.zeros(nn), where=mass > 0)

            statistics[sl] = np.column_stack(
                [
                    mask,
                    cs.clip(0, 1),
                    np.log1p(cnt),
                    np.log1p(near.sum(1)),
                    best,
                    np.log((mass + 0.02 * p) / p).clip(-6, 6),
                    np.log((csum + 0.02 * p) / p).clip(-6, 6),
                    hi / (mass + 1e-9),
                    avg(cs),
                    avg(c["user"]),
                    avg(c["avg"]),
                    avg(c["share"]),
                    np.full(nn, p[mask].sum()),
                ]
            )
            idx = np.lexsort((ids, -b[sl]))
            r = np.empty(nn, "i4")
            r[idx] = np.arange(1, nn + 1)
            cells = c["cat"].astype("i4") * 8 + np.searchsorted(
                [1, 5, 10, 20, 50, 100], r
            )
            rng = np.random.default_rng([991607, int(feed)])
            for cell in np.unique(cells):
                q = np.flatnonzero(cells == cell)
                shuff[a + q] = a + rng.permutation(q)
            if nn == 1:
                data[sq[j] : sq[j + 1]] = 0
                continue
            alt = replacements(np.arange(nn), c["cat"], b[sl], ids)
            argv = [
                np.ascontiguousarray(v, dtype=t)
                for v, t in [
                    (sim, "f4"),
                    (c["cat"], "i4"),
                    (c["pct"], "f4"),
                    (c["user"], "f4"),
                    (c["share"], "f4"),
                    (p, "f8"),
                    (alt, "i4"),
                ]
            ]
            cond = np.empty((4, nn, nn), "f8")
            decoder(nn, *[v.ctypes.data for v in [*argv, *params, cond]])
            mat = data[sq[j] : sq[j + 1]].reshape(nn, nn, 2)
            mat[:, :, 0] = cond[0]
            mat[:, :, 1] = cond[3]
            denom = (p / (1 - p)).sum() - p / (1 - p)
            for t, arm in [(0, "real"), (1, "sham")]:
                baseline = np.log((p @ mat[:, :, t].astype("f8")) / denom)
                err = max(
                    err, float(np.max(abs(baseline - native["unknown_" + arm][sl])))
                )
    data.flush()
    assert err < 5e-5, err
    np.savez(
        WORK / "graph.npz",
        neighbor=neighbor,
        nearA=nearA,
        radius=rad,
        stat=statistics,
        cat=category,
        shuff=shuff,
        prob=prob,
        incoming=incoming,
        sq=sq,
    )
    save(
        "staging",
        {
            "feeds": nf,
            "rows": len(f),
            "conditional_pairs": int(sq[-1]),
            "max_existing_unit_prior_replay_error": err,
            "edges": int((neighbor >= 0).sum()),
        },
    )


if __name__ == "__main__":
    main()
