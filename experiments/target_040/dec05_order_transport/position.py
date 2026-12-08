"""Validate recovered ranking on later ordinary traffic before studying randomized clicks."""

import argparse
import json
import numpy as np
import polars as pl
from ..dec04_readout.ridge import bootstrap
from ..dec04_signal.competition import FLAT
from ..dec04_signal.fit import center
from ..dec04_signal.semantic import rows
from .retrieve import OUT, loadcat
from .score import BASE_COLS, SUPPORT, TRANSFER, read, pct


def data(split, anchors=False):
    if split == "held":
        roster = np.load(OUT / "roster.npz")
        xid = roster["held"]
        source = roster["source_docs"]
        ind = np.searchsorted(source, xid)
        off = read("source", "off")
        n = np.diff(off)[ind]
        rr = rows(off[ind], n)
        base = read("source", "base")[rr]
        f = pl.read_parquet(FLAT / "train/feeds.parquet")[
            loadcat("source-feed-indices")[xid]
        ]
        y = read("source", "rank")[rr]
    else:
        f = pl.read_parquet(FLAT / split / "feeds.parquet")
        n = f["M"].to_numpy()
        base = read(split, "base")
        y = None
    v = read(split, "features")
    K = len(SUPPORT)
    L = len(TRANSFER)
    W = K + 2 * L
    common = np.column_stack([base, v[:, :K], v[:, W : W + K]])
    b = len(BASE_COLS)
    if anchors:
        from .anchors import COMMON, ANGLES

        anchor = read(split, "anchors")
        c, a = len(COMMON), len(ANGLES)
        context = np.column_stack(
            [common, v[:, K : K + L], v[:, W + K : W + K + L], anchor[:, :c]]
        )
        start = context.shape[1]
        x = center(np.column_stack([context, anchor[:, c:]]), n)
        sets = dict(
            scalar=np.arange(b),
            control=np.arange(start),
            single=np.arange(start + 3),
            joint=np.arange(start + a),
            placebo=np.r_[:start, start + a : x.shape[1]],
        )
        return f, n, y, x, sets
    s = common.shape[1]
    t = s + 2 * L
    x = center(
        np.column_stack(
            [
                common,
                v[:, K : K + L],
                v[:, W + K : W + K + L],
                v[:, K + L : W],
                v[:, W + K + L :],
            ]
        ),
        n,
    )
    sets = dict(
        scalar=np.arange(b),
        control=np.arange(s),
        single=np.r_[:s, s + L : t],
        joint=np.arange(t),
        placebo=np.r_[:s, t : x.shape[1]],
    )
    return f, n, y, x, sets


def train(x, y, n, keep, sets):
    # Penalized least squares for the normalized observed production rank, equal weight per feed.
    sel = np.repeat(keep, n)
    scale = np.repeat(1 / np.sqrt(n), n)[sel].astype("f4")
    a = x[sel] * scale[:, None]
    b = y[sel] * scale
    h = a.T @ a / keep.sum()
    g = a.T @ b / keep.sum()
    coef = {}
    for key, c in sets.items():
        hc = h[np.ix_(c, c)].astype("f8")
        l2 = 0.05 * hc.diagonal().clip(0.0005) + 1e-5
        w = np.zeros(x.shape[1], "f4")
        w[c] = np.linalg.solve(hc + np.diag(l2), g[c])
        coef[key] = w
    return coef


def main(anchors):
    f, n, y, x, sets = data("held", anchors)
    stem = "position-anchors" if anchors else "position"
    ts = f["timestamp"].to_numpy()
    u = f["user_id"].to_numpy()
    fi = f["feed_id"].to_numpy()
    late = ts > np.quantile(ts, 0.55)
    a = (ts < ts[late].min()) & ~np.isin(u, u[late & (u > 0)])
    off = np.r_[0, n.cumsum(dtype="i8")]
    coef = train(x, y, n, a, sets)
    r = dict(
        fit=int(a.sum()),
        held=int(late.sum()),
        last_fit_time=int(ts[a].max()),
        first_held_time=int(ts[late].min()),
        scores={},
        paired_spearman={},
    )
    per = {}
    top = {}
    for k, w in coef.items():
        p = x @ w
        rho = []
        hit = []
        sq = []
        for i in np.flatnonzero(late):
            sl = slice(off[i], off[i + 1])
            v = p[sl]
            truth = y[sl]
            rank = pct(v)
            denom = np.sqrt((rank @ rank) * (truth @ truth))
            rho.append(float(rank @ truth / denom) if denom > 0 else 0.0)
            hit.append(float(truth[np.argmax(v)] == truth.max()))
            sq.append(float(np.mean((truth - v) ** 2)))
        per[k] = np.array(rho)
        top[k] = np.array(hit)
        r["scores"][k] = dict(
            spearman=float(np.mean(rho)),
            top1=float(np.mean(hit)),
            rmse=float(np.sqrt(np.mean(sq))),
        )
    for k, b in [("joint", "control"), ("joint", "single"), ("joint", "placebo")]:
        d = per[k] - per[b]
        r["paired_spearman"][f"{k}_vs_{b}"] = dict(
            delta=float(d.mean()), ci95=bootstrap(d, u[late], fi[late], 27727)
        )
    np.savez(OUT / f"{stem}.npz", **coef)
    (OUT / f"{stem}.json").write_text(json.dumps(r, indent=2) + "\n")
    print(r, flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--anchors", action="store_true")
    main(args.parse_args().anchors)
