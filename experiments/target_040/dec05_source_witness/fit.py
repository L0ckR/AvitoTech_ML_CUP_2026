"""Fit and lock native mixtures on held production traffic, before official evaluation."""

import json
import numpy as np
import polars as pl
from scipy.optimize import minimize
from ..dec04_readout.ridge import score, zscore
from ..dec04_signal.competition import FLAT, load
from ..dec04_signal.fit import center
from ..dec04_signal.semantic import rows
from .roster import OUT, MODELS, EDGES


def inputs(split):
    z = np.load(OUT / "roster.npz")
    raw = "train" if split == "source" else split
    f = pl.read_parquet(FLAT / raw / "feeds.parquet")
    sel = z["fidx"] if split == "source" else None
    if sel is not None:
        f = f[sel]
    n = f["M"].to_numpy()
    rr = rows(f["cand_off"].to_numpy(), n) if sel is not None else slice(None)
    members = np.column_stack(
        [
            np.load(
                OUT / f"{tag}-source.npy"
                if sel is not None
                else folder / f"{source}-{split}.npy"
            )
            for tag, (folder, source) in MODELS.items()
        ]
    )
    assert np.isfinite(members).all() and len(members) == int(n.sum())
    zz = np.column_stack([zscore(v, n) for v in members.T])
    ys = load(raw, "cand_target")[rr] if split != "test" else None
    po = load(raw, "cand_pos")[rr] if sel is not None else None
    cc = load(raw, "cand_category_id")[rr].astype("i4")
    v = np.nan_to_num(
        np.column_stack([load(raw, f"cand_f{k}")[rr] for k in range(1, 6)]),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    ).astype("f4")
    return f, n, ys, po, zz, cc, v, members


def poststrat(n):
    target = np.array(
        json.loads((OUT / "roster.json").read_text())["test_length_histogram"],
        dtype="f8",
    )
    target /= target.sum()
    bins = np.digitize(n, EDGES)
    ach = np.bincount(bins, minlength=len(target))
    w = np.divide(target, ach, out=np.zeros_like(target), where=ach > 0)[bins]
    return w / w.sum() * len(w)


def offsets(f, n, y, pos, keep):
    # Learn examination propensity on the opposite buyer fold in source-fit only. No display position is read at inference.
    starts = n.cumsum() - n
    end = np.repeat(np.maximum.reduceat(pos, starts), n)
    slot = np.digitize(pos, [1, 3, 7, 15, 30, 60, 120, 240])
    dist = np.digitize(end - pos, [0, 1, 2, 4, 8, 16], right=True)
    size = np.digitize(np.repeat(n, n), [20, 50, 100, 180])
    endclass = (end >= 30).astype("i4")
    k = ((size * 9 + slot) * 7 + dist) * 2 + endclass
    N = 5 * 9 * 7 * 2
    buyers = f["user_id"].to_numpy()
    feeds = f["feed_id"].to_numpy()
    fold = np.remainder(np.where(buyers > 0, buyers, -1 - feeds.astype("i8")), 2)
    out = np.zeros(len(y), "f4")
    for i in range(2):
        use = np.repeat(keep & (fold != i), n)
        group = k[use]
        ct = np.bincount(group, minlength=N).reshape(5, 9, 7, 2)
        s = np.bincount(group, weights=y[use], minlength=N).reshape(5, 9, 7, 2)
        prior = (s.sum(0) + 0.5) / (ct.sum(0) + 20)
        pred = np.log(np.clip((s + 40 * prior) / (ct + 40), 0.0003, 0.95)).reshape(-1)
        held = np.repeat(fold == i, n)
        out[held] = pred[k[held]]
    return out


def permutations(f, n, cc, zz):
    off = np.r_[0, np.cumsum(n, dtype="i8")]
    ids = f["feed_id"].to_numpy()
    shuffled = np.empty_like(zz)
    ix = np.arange(len(zz), dtype="i4")
    for i, (a, b) in enumerate(zip(off[:-1], off[1:])):
        rng = np.random.default_rng(55013 + int(ids[i]) * 1613)
        shuffled[a:b] = zz[a:b][:, rng.permutation(zz.shape[1])]
        order = np.lexsort((rng.random(b - a), cc[a:b]))
        c = cc[a:b][order]
        st = np.r_[0, np.flatnonzero(c[1:] != c[:-1]) + 1]
        ends = np.r_[st[1:] - 1, len(order) - 1]
        nxt = np.roll(order, -1)
        nxt[ends] = order[st]
        ix[a + order] = a + nxt
    np.testing.assert_array_equal(cc, cc[ix])
    np.testing.assert_array_equal(zz.mean(1, dtype="f8"), shuffled.mean(1, dtype="f8"))
    return shuffled, ix


def design(f, n, z, cc, v):
    avg = z.mean(1)
    dz = z - avg[:, None]
    g = np.repeat(np.arange(len(n), dtype="i4"), n)
    sd = z.std(1)
    cg = g.astype("i8") * 64 + cc
    cnt = np.bincount(cg, minlength=len(n) * 64).clip(1)
    cm = (np.bincount(cg, weights=avg, minlength=len(cnt)) / cnt)[cg]
    sz = cnt[cg]
    ent = np.tanh(np.log(n / 65.0))[g]
    hl = np.tanh(np.log1p(f["H"].to_numpy()) / 3 - 1)[g]
    nondefault = (v < 0.001) | (v > 0.999)
    marg = np.column_stack(
        [
            dz,
            dz * np.tanh(avg[:, None]),
            dz * ent[:, None],
            dz * hl[:, None],
            dz * (np.tanh(2 * sd)[:, None]),
        ]
    )
    pref = np.column_stack(
        [
            v,
            v * v,
            v * np.tanh(avg[:, None]),
            nondefault,
            sd,
            np.log1p(sz),
            sz / n[g],
            (avg - cm),
            np.tanh(4 * sd) * (avg - cm),
            np.tanh(avg) * np.log1p(sz),
        ]
    )
    x = center(np.column_stack([marg, pref]), n)
    return x, marg.shape[1]


def fit_mix(z, n, y, weights, exam, l2):
    start = np.r_[0, np.cumsum(n, dtype="i8")][:-1]
    cl = np.add.reduceat(y, start)
    t = y / np.repeat(cl.clip(min=1), n)
    gw = weights * (cl > 0)
    gw = gw / gw.sum()
    wr = np.repeat(gw, n)
    u = np.full(z.shape[1], 1 / z.shape[1])

    def obj(w):
        val = z @ w + exam
        vmax = np.maximum.reduceat(val, start)
        a = np.exp(val - np.repeat(vmax, n))
        den = np.add.reduceat(a, start)
        err = a / np.repeat(den, n) - t
        loss = gw @ (np.log(den) + vmax - np.add.reduceat(val * t, start))
        return loss + 0.5 * l2 * ((w - u) @ (w - u)), z.T @ (wr * err) + l2 * (w - u)

    sol = minimize(
        obj,
        u,
        jac=True,
        bounds=[(0, 1)] * len(u),
        constraints=dict(
            type="eq", fun=lambda p: p.sum() - 1.0, jac=lambda p: np.ones_like(p)
        ),
        method="SLSQP",
        options=dict(maxiter=120, ftol=1.0e-10),
    )
    assert sol.success, sol.message
    return sol.x.astype("f4")


def newton(x, a, y, n, weights):
    st = n.cumsum() - n
    rows = np.repeat(np.arange(len(st)), n)
    hit = np.add.reduceat(y, st)
    w = weights * (hit > 0)
    w = w / w.sum()
    t = y / np.repeat(hit.clip(1), n)
    p = np.exp(a - np.repeat(np.maximum.reduceat(a, st), n))
    p /= np.repeat(np.add.reduceat(p, st), n)
    mu = np.add.reduceat(x * p[:, None], st, axis=0)
    xt = (x - mu[rows]) * np.sqrt((p * w[rows]).astype("f4"))[:, None]
    return (xt.T @ xt).astype("f8"), (x.T @ ((t - p) * w[rows])).astype("f8")


def weights_from(st, reg, cols):
    h, g = st
    hc = h[:cols, :cols]
    l2 = reg * hc.diagonal().clip(0.005) + 0.001
    w = np.zeros(len(g), "f4")
    w[:cols] = np.linalg.solve(hc + np.diag(l2), g[:cols])
    return w


def primary(n, y, s):
    return float(np.average(score(n, y, s), weights=poststrat(n)))


def select(z, n, y, idx, exam, permuted):
    tr, dev = idx == 0, idx == 1
    trr = np.repeat(tr, n)
    dr = np.repeat(dev, n)
    wt = poststrat(n[tr])

    def fitted(X):
        scores = []
        weights = []
        trz = X[trr].astype("f8")
        yy = y[trr]
        nn = n[tr]
        base = np.full(z.shape[1], 1 / z.shape[1], dtype="f4")
        weights.append(base)
        scores.append(
            dict(reg=None, exam=None, dev=primary(n[dev], y[dr], X[dr] @ base))
        )
        for alpha in (0.0, 0.85):
            for reg in (0.0, 0.02, 0.15):
                w = fit_mix(trz, nn, yy, wt, (alpha * exam[trr]).astype("f8"), reg)
                weights.append(w)
                scores.append(
                    dict(reg=reg, exam=alpha, dev=primary(n[dev], y[dr], X[dr] @ w))
                )
        k = max(range(len(scores)), key=lambda i: scores[i]["dev"])
        return weights[k], scores[k], scores

    w, sel, grid = fitted(z)
    wp, pick, pg = fitted(permuted)
    return w, wp, dict(mixed=sel, shuffled=pick, grid=grid, placebo_grid=pg)


def choose_head(x, split, n, y, base, exam, cut, perm):
    tr = split == 0
    dev = split == 1
    rr = np.repeat(tr, n)
    dd = np.repeat(dev, n)
    sw = poststrat(n[tr])
    record = {}
    best = {}
    for name in ("gate", "conditional", "permuted"):
        real = x if name != "permuted" else x[perm]
        d = cut if name == "gate" else x.shape[1]
        b = base[dd]
        v = real[dd]
        candidates = [
            (primary(n[dev], y[dd], b), 0.0, 0.0, 0.0, np.zeros(x.shape[1], "f4"))
        ]
        for alpha in (0.0, 0.85):
            st = newton(real[rr], base[rr] + alpha * exam[rr], y[rr], n[tr], sw)
            for reg in (0.25, 1.0, 4.0):
                w = weights_from(st, reg, d)
                delta = v @ w
                for s in (0.15, 0.45, 1.0):
                    candidates.append(
                        (primary(n[dev], y[dd], b + s * delta), alpha, reg, s, s * w)
                    )
        rank = max(range(len(candidates)), key=lambda i: candidates[i][0])
        value, alpha, reg, s, coef = candidates[rank]
        best[name] = coef
        record[name] = dict(dev=value, exam=alpha, reg=reg, scale=s)
    return best, record


def apply(z, shuf, w, wp, x, perm, coef):
    b = z @ w
    return dict(
        equal=z.mean(1),
        convex=b,
        identity_shuffled=shuf @ wp,
        gate=b + x @ coef["gate"],
        conditional=b + x @ coef["conditional"],
        permuted=b + x[perm] @ coef["permuted"],
    )


def boot_w(a, n):
    rng = np.random.default_rng(559922)
    weight = poststrat(n)
    draw = []
    for _ in range(30):
        ix = rng.integers(len(n), size=(50, len(n)))
        draw.extend((a[ix] * weight[ix]).sum(1) / weight[ix].sum(1))
    return np.quantile(draw, [0.025, 0.975]).tolist()


def main():
    f, n, y, pos, z, cc, v, raw = inputs("source")
    s = np.load(OUT / "roster.npz")
    part = s["partition"]
    prob = s["prob"]
    assert np.all(np.diff(part) >= 0)
    p, perm = permutations(f, n, cc, z)
    x, cut = design(f, n, z, cc, v)
    exam = offsets(f, n, y, pos, part == 0)
    w, wp, mx = select(z, n, y, part, exam, p)
    coef, hp = choose_head(x, part, n, y, z @ w, exam, cut, perm)
    pred = apply(z, p, w, wp, x, perm, coef)
    pred.update({m: z[:, i] for i, m in enumerate(MODELS)})
    pred["equal_raw"] = raw.mean(1)
    r = dict(
        models=list(MODELS),
        convex_weights=w.tolist(),
        placebo_weights=wp.tolist(),
        mixture=mx,
        heads=hp,
        source={},
        dim=x.shape[1],
        gating_dim=cut,
        permuted_rows=int(np.sum(perm != np.arange(len(perm)))),
    )
    for name, mask in [
        ("fit", part == 0),
        ("dev", part == 1),
        ("held", part == 2),
        ("held_p08", (part == 2) & (prob >= 0.8)),
    ]:
        rr = np.repeat(mask, n)
        nn = n[mask]
        yy = y[rr]
        sw = poststrat(nn)
        per = {k: score(nn, yy, v[rr]) for k, v in pred.items()}
        r["source"][name] = dict(
            feeds=int(mask.sum()),
            effective_feeds=float(sw.sum() ** 2 / (sw @ sw)),
            raw={k: float(v.mean()) for k, v in per.items()},
            target_length_weighted={
                k: float(np.average(v, weights=sw)) for k, v in per.items()
            },
            paired={},
        )
        for a, b in [
            ("convex", "equal"),
            ("convex", "identity_shuffled"),
            ("conditional", "convex"),
            ("conditional", "permuted"),
            ("gate", "convex"),
        ]:
            d = per[a] - per[b]
            r["source"][name]["paired"][f"{a}_vs_{b}"] = dict(
                delta=float(np.average(d, weights=sw)), ci95=boot_w(d, nn)
            )
    # Freeze all source choices before reading an official click. Source-dev selects the end-to-end arm.
    options = ["equal", "convex", "gate", "conditional"]
    best = max(options, key=lambda k: r["source"]["dev"]["target_length_weighted"][k])
    r["chosen"] = best
    np.savez(OUT / "frozen.npz", convex=w, identity_shuffled=wp, **coef, primary=best)
    (OUT / "source-results.json").write_text(json.dumps(r, indent=2) + "\n")
    print(
        "locked",
        best,
        r["convex_weights"],
        r["heads"],
        r["source"]["held"]["target_length_weighted"],
        flush=True,
    )


if __name__ == "__main__":
    main()
