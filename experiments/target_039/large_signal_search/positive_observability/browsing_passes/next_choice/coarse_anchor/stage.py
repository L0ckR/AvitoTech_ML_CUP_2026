"""Cluster the actual slate from item vectors and category, and stage conditional readouts."""

import itertools
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from ..data import ARCHIVE, Shard, candidate, hash64, parts, vectors
from ..data import WORK as SRC
from ..infer import model_logits

HERE = Path(__file__).resolve().parent
WORK = SRC / "coarse-anchor"
K = 8
OBS = ("exact", "center", "top", "wrong", "random", "sham_center")


def save(name, value):
    (HERE / (name + ".json")).write_text(
        json.dumps(value, indent=2, allow_nan=False, default=lambda x: x.item()) + "\n"
    )


def cluster(c, b):
    u = c["u"]
    cat = c["cat"]
    size = len(b)
    p = softmax(b.astype("f8"))
    d = np.clip((1 - u @ u.T) * 0.375, 0, 0.75) + 0.25 * (cat[:, None] != cat[None, :])
    np.fill_diagonal(d, 0)
    wanted = min(K, int(np.ceil(np.sqrt(size / 2))))
    med = [int(np.argmax(p))]
    near = d[med[0]].copy()
    for _ in range(1, wanted):
        priority = near * np.sqrt(p * size + 0.05)
        priority[med] = -1
        new = int(np.argmax(priority))
        if priority[new] <= 1e-8:
            break
        med.append(new)
        near = np.minimum(near, d[new])
    med = np.array(med, "i4")
    for j in range(4):
        label = d[:, med].argmin(1)
        label[med] = np.arange(len(med))
        members = [np.flatnonzero(label == g) for g in range(len(med))]
        cost = [d[np.ix_(ids, ids)] @ p[ids] for ids in members]
        new = np.array([ids[np.argmin(v)] for ids, v in zip(members, cost)], "i4")
        if j == 3 or np.array_equal(new, med):
            break
        med = new
    order = [ids[np.lexsort((ids, -p[ids], v))] for ids, v in zip(members, cost)]
    return label, order, d, p


def alt_order(ids, d, p):
    return (
        ids[np.lexsort((ids, -p[ids], d[np.ix_(ids, ids)] @ p[ids]))]
        if len(ids)
        else ids
    )


def neutral(cond, rep, alt, reference, exclude, size):
    if rep < 0:
        return np.zeros(size, "f4")
    z = cond[reference[rep]].copy()
    if alt >= 0:
        z[rep] = cond[reference[alt], rep]
    else:
        keep = np.ones(size, bool)
        keep[rep] = False
        if exclude >= 0:
            keep[exclude] = False
        z[rep] = z[keep].mean() if keep.any() else 0
    return z


def predicted(c, b, ids, d, groups, p, model, a=-1):
    size = len(b)
    med = [int(k[0]) for k in groups]
    alt = [int(m[1]) if len(m) > 1 else -1 for m in groups]
    obs = None
    aux = {}
    if a >= 0:
        ag = next(k for k, ix in enumerate(groups) if a in ix)
        member = groups[ag]
        reduced = alt_order(member[member != a], d, p)
        other = [k for k in range(len(groups)) if k != ag]

        def matched(k):
            return abs(np.log(p[groups[k]].sum() / p[member].sum())) + abs(
                np.log(len(groups[k]) / len(member))
            )

        wc = min(other, key=matched) if other else -1
        order_top = (
            reduced[np.lexsort((ids[reduced], -b[reduced]))]
            if len(reduced)
            else reduced
        )
        options = np.flatnonzero(np.arange(size) != a)
        rnd = (
            options[
                np.argmin(
                    hash64(
                        ids[options].astype("u8")
                        + np.uint64(ids[a])
                        + np.uint64(941357)
                    )
                )
            ]
            if len(options)
            else -1
        )
        groups_obs = [
            np.array([a]),
            reduced,
            order_top,
            groups[wc] if wc >= 0 else np.array([], int),
            np.array([rnd]),
            reduced,
        ]
        obs = [
            [int(v[0]) if len(v) else -1, int(v[1]) if len(v) > 1 else -1]
            for v in groups_obs
        ]
        aux = {
            "supported": len(reduced) > 0,
            "group": ag,
            "size": len(member),
            "mass": p[member].sum(),
        }
    need = np.unique(np.r_[med, alt, np.asarray(obs if obs else [], dtype=int).ravel()])
    need = need[need >= 0]
    lookup = {v: j for j, v in enumerate(need)}
    mat = model_logits(c, need, model)
    deploy = {
        k: np.column_stack(
            [neutral(v, r, t, lookup, -1, size) for r, t in zip(med, alt)]
        )
        for k, v in mat.items()
    }
    reveal = {}
    if obs:
        for k, (r, t) in zip(OBS, obs):
            arm = "sham" if k == "sham_center" else "real"
            if k == "exact":
                reveal[k] = mat["real"][lookup[a]].copy()
            else:
                reveal[k] = neutral(mat[arm], r, t, lookup, a, size)
    return deploy, reveal, aux


def all_profiles(keys):
    n = len(keys)
    length = np.zeros(n, "i4")
    time = np.zeros(n, "i4")
    uid = np.zeros(n, "i4")
    user = np.zeros((n, 128), "f4")
    idx = np.full((n, 16), -1, "i4")
    cat = np.full((n, 16), -1, "i2")
    for part in parts("val"):
        sh = Shard("val", part)
        j = np.searchsorted(keys, sh.feed)
        np.testing.assert_array_equal(keys[j], sh.feed)
        length[j] = sh.size
        time[j] = sh.timestamp
        uid[j] = sh.uid
        raw = sh.user.astype("f4")
        user[j] = raw / np.linalg.norm(raw, axis=1, keepdims=True).clip(1)
        ii = sh.hidx[:, :16].copy()
        cc = sh.hcat[:, :16].copy()
        ii[np.arange(16)[None, :] >= sh.hlen[:, None]] = -1
        idx[j] = ii
        cat[j] = cc
    order = np.lexsort((keys, time))
    cut = np.r_[0, np.flatnonzero(np.diff(time[order])) + 1, n]
    foreign = np.full(n, -1, "i4")
    pool = [[] for _ in range(3)]
    strata = np.searchsorted([50, 119], length)
    for a, b in itertools.pairwise(cut):
        for j in order[a:b]:
            for alt in (strata[j], *[u for u in range(3) if u != strata[j]]):
                donor = next((k for k in reversed(pool[alt]) if uid[k] != uid[j]), None)
                if donor is not None:
                    foreign[j] = donor
                    break
        for j in order[a:b]:
            if uid[j] > 0:
                pool[strata[j]].append(j)
    valid = foreign >= 0
    assert np.all(time[foreign[valid]] < time[valid]) and np.all(
        uid[foreign[valid]] != uid[valid]
    )
    return user, idx, cat, foreign


def fields(c, p, groups, d, b, profile):
    cost = []
    usr, av, best, share = profile
    # Four intrinsic statistics of the five raw numeric fields plus group-specific personal evidence.
    for ix in groups:
        w = p[ix] / p[ix].sum()
        m = ix[0]
        k = len(ix)
        cat = c["cat"][ix]
        personal = np.column_stack([usr[ix], av[ix], best[ix], share[ix]])
        cost.append(
            np.r_[
                np.log(k),
                np.log(k / len(b)),
                np.log(p[ix].sum()),
                np.log(p[ix].max()),
                b[ix].max() - b.mean(),
                w @ b[ix] - b.mean(),
                b[ix].std(),
                p[ix].max() / p[ix].sum(),
                np.mean(cat == c["cat"][m]),
                w @ d[m, ix],
                np.max(d[m, ix]),
                np.mean(~np.any(c["u"][ix], axis=1)),
                w @ c["pct"][ix],
                np.max(c["pct"][ix], axis=0),
                w @ personal,
                personal.max(axis=0),
                personal[0],
            ]
        )
    return np.asarray(cost, "f4")


def staged():
    WORK.mkdir(exist_ok=True)
    src = dict(np.load(ARCHIVE))
    off = src["off"]
    f, i, b = (src[k] for k in "fib")
    keys = f[off[:-1]]
    orig = dict(np.load(SRC / "val.npz"))
    model = dict(np.load(SRC / "model.npz"))
    replay_max = 0.0
    nfeed = len(keys)
    user, idx, cat, foreign = all_profiles(keys)
    bank = vectors("val")
    membership = np.zeros(len(f), "i1")
    gsize = np.zeros(nfeed, "i1")
    dx = np.zeros((nfeed, K, 34), "f4")
    shamx = dx.copy()
    mass = np.zeros((nfeed, K), "f4")
    condition = {
        k: np.lib.format.open_memmap(
            WORK / (k + "-conditional.npy"), mode="w+", dtype="f4", shape=(len(f), K)
        )
        for k in ["real", "sham"]
    }
    reveal = np.zeros((len(f), len(OBS)), "f4")
    obs_size = np.zeros(nfeed, "i2")
    obs_group = np.full(nfeed, -1, "i1")
    for part in parts("val"):
        sh = Shard("val", part)
        for loc, feed in enumerate(sh.feed):
            j = np.searchsorted(keys, feed)
            sl = slice(off[j], off[j + 1])
            raw = slice(sh.offset[loc], sh.offset[loc + 1])
            slots = np.argsort(sh.iid[raw], kind="stable")
            ids = i[sl]
            np.testing.assert_array_equal(sh.iid[raw][slots], ids)
            c = candidate(sh, loc, slots, bank)
            base = b[sl].astype("f8")
            lb, grp, dist, p = cluster(c, base)
            kg = len(grp)
            membership[sl] = lb
            gsize[j] = kg
            mass[j, :kg] = [p[h].sum() for h in grp]
            prof = [c["user"], c["avg"], c["static"][:, -1], c["share"]]
            k = foreign[j]
            foreign_prof = [np.zeros(len(p), "f4") for _ in range(4)]
            if k >= 0:
                valid = idx[k] >= 0
                foreign_prof[0] = c["u"] @ user[k]
                if valid.any():
                    h = bank[idx[k, valid]].astype("f4")
                    h /= np.linalg.norm(h, axis=1, keepdims=True).clip(1)
                    z = c["u"] @ h.T
                    foreign_prof[1:] = [
                        z.mean(1),
                        z.max(1),
                        (c["cat"][:, None] == cat[k, valid]).mean(1),
                    ]
            dx[j, :kg] = fields(c, p, grp, dist, base, prof)
            shamx[j, :kg] = fields(c, p, grp, dist, base, foreign_prof)
            a = int(orig["seed"][j] - off[j]) if orig["valid"][j] else -1
            deploy, obs, aux = predicted(c, base, ids, dist, grp, p, model, a)
            for arm, mat in deploy.items():
                condition[arm][sl, :kg] = mat
            if a >= 0:
                obs_size[j] = aux["size"]
                obs_group[j] = aux["group"]
                for t, key in enumerate(OBS):
                    reveal[sl, t] = obs[key]
                replay_max = max(
                    replay_max,
                    float(np.max(np.abs(obs["exact"] - orig["observed_real"][sl]))),
                )
                assert replay_max < 3e-5, replay_max
                reveal[sl, 0] = orig["observed_real"][sl]
    for mat in condition.values():
        mat.flush()
    np.testing.assert_allclose(mass.sum(1), 1, atol=2e-6)
    np.savez(
        WORK / "val.npz",
        membership=membership,
        gsize=gsize,
        dx=dx,
        shamx=shamx,
        mass=mass,
        reveal=reveal,
        obs_size=obs_size,
        obs_group=obs_group,
        foreign=foreign,
    )
    save(
        "staging",
        {
            "feeds": nfeed,
            "rows": len(f),
            "clusters": int(gsize.sum()),
            "empty_foreign_profiles": int((foreign < 0).sum()),
            "observed": int(orig["valid"].sum()),
            "max_exact_replay_error": replay_max,
        },
    )


if __name__ == "__main__":
    staged()
