"""Fit market preferences to case/control outcomes for an identical displayed item."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .factors import normalize, project_raw
from .stage import ARCHIVE, WORK, STAGE, build, hash64, matrix, read, save
from ..item_response_context import bank
from ..market.graph import embeddings, RAW_VAL
from ..sequential_transducer.data import RAW
from ..target_guided_updates.evaluate import assess, compare, official_scorer
from .evaluate import GRID


def pack(f, i):
    return (f.astype("u8") << np.uint64(32)) | i.astype("u8")


def pairs():
    docs = dict(np.load(bank.WORK / "docs.npz"))
    ids = read(bank.WORK, "ids")
    rows = np.memmap(bank.WORK / "grouped.bin", mode="r", dtype=bank.DT)
    with np.load(bank.WORK / "matches.npz") as sel:
        case = rows[sel["case"]]
        control = rows[sel["control"]]
    item = ids[case["item"]]
    assert np.array_equal(case["item"], control["item"])
    f1, f2 = (docs["feed"][r["doc"]] for r in (case, control))
    u1, u2 = (docs["uid"][r["doc"]] for r in (case, control))
    assert np.all(u1 != u2)
    feed = np.unique(np.r_[f1, f2])
    if not (WORK / "case-feed.npy").exists():
        build("train", read(WORK, "words"), requested=feed, name="case")
    np.testing.assert_array_equal(feed, read(WORK, "case-feed"))
    keys = np.r_[pack(f1, item), pack(f2, item)]
    unique, inverse = np.unique(keys, return_inverse=True)
    assert unique.size == len(keys)
    ix = np.full(len(unique), -2, "i4")
    for p in sorted((STAGE / "train").glob("[0-9][0-9][0-9]")):
        ff = read(p, "feed")
        use = np.isin(ff, feed)
        lens = read(p, "size")
        keep = np.repeat(use, lens)
        code = pack(np.repeat(ff[use], lens[use]), read(p, "iid")[keep])
        dest = np.searchsorted(unique, code)
        ok = (dest < len(unique)) & (unique[dest.clip(max=len(unique) - 1)] == code)
        ix[dest[ok]] = read(p, "idx")[keep][ok]
    assert (ix != -2).all()
    positive, negative = np.split(ix[inverse], 2)
    valid = (positive >= 0) & (negative >= 0)
    tab = embeddings(RAW["train"])
    e = tab[positive.clip(0)]
    np.testing.assert_array_equal(e[valid], tab[negative[valid]])
    e[~valid] = 0
    feat = normalize(e.astype("f4"))
    np.savez(
        WORK / "case-metadata.npz",
        item=item,
        u1=u1,
        u2=u2,
        f1=np.searchsorted(feed, f1),
        f2=np.searchsorted(feed, f2),
        e=feat,
    )


def bilinear(delta, item, sign):
    # Scale to roughly unit standard deviation per coordinate. The same scaling is folded into W at export.
    d = delta.astype("f8") * 4
    x = item.astype("f8") * np.sqrt(item.shape[1])

    def obj(flat):
        w = flat.reshape(d.shape[1], x.shape[1])
        score = np.sum((d @ w) * x, axis=1) * sign
        du = -sign * expit(-score) / len(score)
        return np.logaddexp(0, -score).mean() + 0.10 * (flat @ flat), (
            (d.T * du) @ x
        ).ravel() + 0.20 * flat

    result = minimize(
        obj,
        np.zeros(d.shape[1] * x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 100, "ftol": 1e-12, "gtol": 1e-7},
    )
    assert result.success, result.message
    return (
        result.x.reshape(d.shape[1], x.shape[1]) * 4 * np.sqrt(item.shape[1])
    ).astype("f4")


def validation_vectors(d):
    with np.load("/tmp/avito-forecast-state-full/val.npz") as raw:
        f = np.repeat(raw["feed"], np.diff(raw["offset"]))
        i = raw["item"]
        order = np.lexsort((i, f))
        np.testing.assert_array_equal(f[order], d["f"])
        np.testing.assert_array_equal(i[order], d["i"])
        ix = raw["cand_idx"][order]
    e = embeddings(RAW_VAL)[ix.clip(0)].astype("f4")
    e[ix < 0] = 0
    return normalize(e)


def run():
    d = dict(np.load(ARCHIVE))
    case = dict(np.load(WORK / "case-metadata.npz"))
    item, u1, u2, f1, f2, e = (case[k] for k in ("item", "u1", "u2", "f1", "f2", "e"))
    ev = validation_vectors(d)
    itemv = d["i"]
    sizes = np.diff(d["off"])
    groupv = np.repeat(np.arange(len(sizes)), sizes)
    x1, x2 = matrix("case", "demand"), matrix("case", "shown")
    v1, v2 = matrix("val", "demand"), matrix("val", "shown")
    arms = ("real", "shuffled", "history")
    pred = np.zeros((len(itemv), len(arms)), "f4")
    summary = {}
    coef = {}
    # Two disjoint sets of buyers and disjoint exact item IDs. Each fold drops crossing pairs.
    ku1 = hash64(u1.astype("u8") + 32151) % 5
    ku2 = hash64(u2.astype("u8") + 32151) % 5
    ki = hash64(item.astype("u8") + 11021) % 3
    test = (ku1 <= 1) & (ku2 <= 1) & (ki == 0)
    learn = (ku1 > 1) & (ku2 > 1) & (ki != 0)
    assert not np.intersect1d(
        np.r_[u1[test], u2[test]], np.r_[u1[learn], u2[learn]]
    ).size
    assert not np.intersect1d(item[test], item[learn]).size
    for half in (0, 1):
        fac = dict(np.load(WORK / f"factors-{half}.npz"))
        h, _, r = project_raw(x1, x2, fac)
        hh, _, rr = project_raw(v1, v2, fac)
        eligible = (
            (hash64(item) & 1 != half)
            & e.any(axis=1)
            & r[f1].any(axis=1)
            & r[f2].any(axis=1)
        )
        val = (hash64(itemv) & 1 != half) & ev.any(axis=1) & rr[groupv].any(axis=1)
        summary[half] = {
            "support": int(eligible.sum()),
            "fit": int((learn & eligible).sum()),
            "check": int((test & eligible).sum()),
            "checked_items": int(len(np.unique(item[test & eligible]))),
            "val_rows": int(val.sum()),
        }
        noise = np.random.default_rng(71482 + half).choice([-1.0, 1.0], size=len(item))
        for col, (name, state, query) in enumerate(
            (("real", r, rr), ("shuffled", r, rr), ("history", h, hh))
        ):
            delta = state[f1] - state[f2]
            label = noise if name == "shuffled" else np.ones(len(delta))
            m = learn & eligible
            w = bilinear(delta[m], e[m], label[m])
            t = test & eligible
            dv = ((delta[t] @ w) * e[t]).sum(1)
            summary[half][name] = dict(
                correct=int((dv > 0).sum()),
                ties=int((dv == 0).sum()),
                log_loss=float(np.logaddexp(0, -dv).mean()),
            )
            w = bilinear(delta[eligible], e[eligible], label[eligible])
            coef[f"{name}-{half}"] = w
            ix = np.flatnonzero(val)
            for start in range(0, len(ix), 30000):
                ids = ix[start : start + 30000]
                pred[ids, col] = np.sum((query[groupv[ids]] @ w) * ev[ids], axis=1)
    assert np.isfinite(pred).all()
    np.savez(WORK / "matched-weights.npz", **coef)
    np.save(WORK / "matched-scores.npy", pred)
    save("matched-source", summary)
    judge(d, pred, arms)


def judge(d, pred, arms):
    f, i, y, b, off = (d[k] for k in ("f", "i", "y", "b", "off"))
    n = np.diff(off)

    def rms(v):
        a = v.astype("f8")
        a -= np.repeat(np.add.reduceat(a, off[:-1]) / n, n)
        return np.sqrt((np.add.reduceat(a * a, off[:-1]) / n)[d["fit"]].mean())

    scale = np.array([rms(b) / rms(v) for v in pred.T])
    scale[1] = scale[0]

    def metric(w, k, a, check=False):
        m = np.repeat(d[w], n)
        score = (b[m].astype("f8") + a * scale[k] * pred[m, k]).astype("f4")
        return assess(score, f[m], i[m], y[m], official_scorer() if check else None)

    ref = {w: metric(w, 0, 0, True) for w in ("cal", "early", "late")}
    curves = {
        k: [
            float((metric("cal", j, w)["ndcg"] - ref["cal"]["ndcg"]).mean())
            for w in GRID
        ]
        for j, k in enumerate(arms)
    }
    weights = {k: GRID[int(np.argmax(v))] for k, v in curves.items()}
    waves = {}
    for w in ref:
        yy = y[np.repeat(d[w], n)]
        waves[w] = {}
        for label, ws in (
            ("selected", weights),
            ("equal", dict.fromkeys(arms, weights["real"])),
            ("fixed", dict.fromkeys(arms, 1 / 8)),
        ):
            p = {k: metric(w, j, ws[k], True) for j, k in enumerate(arms)}
            waves[w][label] = {k: compare(v, ref[w], yy) for k, v in p.items()}
            waves[w][label]["vs_shuffled"] = compare(p["real"], p["shuffled"], yy)
    ok = weights["real"] > 0 and all(
        waves[w]["equal"][k]["delta"] > 0
        for w in ("early", "late")
        for k in ("real", "vs_shuffled")
    )
    save(
        "matched-results",
        dict(
            grid=GRID,
            curves=curves,
            weights=weights,
            scales=scale.tolist(),
            waves=waves,
            eligible_for_test=bool(ok),
        ),
    )
    print(
        weights, {w: r["equal"]["real"]["delta"] for w, r in waves.items()}, flush=True
    )


if __name__ == "__main__":
    if not (WORK / "case-metadata.npz").exists():
        pairs()
    run()
