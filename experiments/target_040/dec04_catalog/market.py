"""Learn category-conditional market choice on later bounded-train slates with earlier market IDs."""

import argparse
import json

import numba as nb
import numpy as np
import polars as pl
from experiments.target_040.dec04_signal.competition import FLAT, load, normalized
from experiments.target_040.dec04_signal.semantic import rows
from .catalog import OUT
from .features import mapids, fill_slate_regions

R = 64
C = 54
W = 129 + 3 * R
NAMES = (
    "user_tower_market",
    "overall_conditional_market",
    "category_conditional_market",
    "region_prior_by_category",
    "history_transfer",
    "user_transfer",
    "geographic_rank_within_current_category",
    "user_market_vs_f2",
)


@nb.njit
def profiles(hi, rr, cc, ev, o, n):
    allp = np.zeros((len(n), R), np.float32)
    recent = np.zeros_like(allp)
    category = np.zeros((len(n), C, R), np.float32)
    for f in range(len(n)):
        ids = np.empty(96, np.int32)
        nn = 0
        for k in range(n[f]):
            h = o[f] + k
            r = rr[h]
            if r < 0:
                continue
            duplicate = False
            for z in range(nn):
                if ids[z] == hi[h]:
                    duplicate = True
                    break
            if duplicate:
                continue
            ids[nn] = hi[h]
            nn += 1
            q = (1.0 if ev[h] == 1 else 1.8) / np.sqrt(1 + k / 5.0)
            allp[f, r] += q
            recent[f, r] += q * np.exp(-k / 7.0)
            category[f, cc[h], r] += q
    return allp, recent, category


@nb.njit
def targets(labels, cc, reg, po, offset, sz):
    ans = np.zeros((int(labels.sum()), R), np.float32)
    lookup = np.zeros(len(ans), np.int64)
    total = 0
    for f in range(len(sz)):
        a = offset[f]
        b = a + sz[f]
        for r in range(a, b):
            if labels[r] <= 0 or reg[r] < 0:
                continue
            y = ans[total]
            mass = 0.0
            for j in range(a, b):
                if labels[j] > 0 or cc[j] != cc[r] or reg[j] < 0:
                    continue
                delta = abs(np.log1p(po[r]) - np.log1p(po[j]))
                w = 1 / (1.0 + delta / 0.22) ** 2
                y[reg[j]] -= w
                mass += w
            if mass <= 0:
                continue
            y /= mass
            y[reg[r]] += 1.0
            if y[reg[r]] < 0.005:
                ans[total] = 0.0
                continue
            lookup[total] = f * C + cc[r]
            total += 1
    return lookup[:total], ans[:total]


def root_probs(v):
    return np.sqrt(v / np.maximum(v.sum(axis=-1, keepdims=True), 1.0))


def design(u, allp, recent, cats, look):
    ff, cc = np.divmod(look, C)
    return np.column_stack(
        (np.ones(len(ff), "f4"), u[ff], allp[ff], recent[ff], cats[ff, cc])
    ).astype("f4")


def batch_source(split, ids, keys, reg_class):
    f = pl.read_parquet(FLAT / split / "feeds.parquet")
    off, hof, n, h = [f[k].to_numpy() for k in ("cand_off", "hist_off", "M", "H")]
    ci, cc, hi, hc, ev, user, f2 = [
        load(split, k)
        for k in (
            "cand_item_id",
            "cand_category_id",
            "hist_item_id",
            "hist_category_id",
            "hist_event_type",
            "user_emb",
            "cand_f2",
        )
    ]
    lab = load(split, "cand_target") if split == "train" else None
    po = load(split, "cand_pos") if split == "train" else None
    for p in range(0, len(ids), 640):
        fs = ids[p : p + 640]
        ns = n[fs]
        hs = np.minimum(h[fs], 96)
        cr = rows(off[fs], ns)
        hr = rows(hof[fs], hs)
        idx = mapids(ci[cr], keys)
        ci_region = np.where(idx >= 0, reg_class[np.maximum(idx, 0)], -1).astype("i4")
        cx = np.ascontiguousarray(f2[cr])
        localoff = ns.cumsum() - ns
        fill_slate_regions(ci_region, cx, localoff, ns)
        hx = mapids(hi[hr], keys)
        hreg = np.where(hx >= 0, reg_class[np.maximum(hx, 0)], -1).astype("i4")
        ga, gr, gc = profiles(hi[hr], hreg, hc[hr], ev[hr], hs.cumsum() - hs, hs)
        sa = ga.sum(1)
        u = normalized(user[fs])
        yield (
            (
                cr,
                ns,
                sa,
                u,
                root_probs(ga),
                root_probs(gr),
                root_probs(gc),
                cx,
                cc[cr],
                ci_region,
            ),
            ((lab[cr], po[cr]) if lab is not None else None),
        )


def fit_market():
    src = np.load(OUT / "source-feed-indices.npy")
    stop = json.loads((OUT / "regions.json").read_text())["source_feeds"]
    frame = pl.read_parquet(FLAT / "train/feeds.parquet")
    cutoff = frame["timestamp"].to_numpy()[src[stop - 1]]
    ids = src[stop:][frame["timestamp"].to_numpy()[src[stop:]] > cutoff]
    keys = np.load(OUT / "item-ids.npy", mmap_mode="r")
    original = np.load(OUT / "region-id.npy")
    top = np.argsort(np.bincount(original[original >= 0]))[-R:]
    remap = np.full(original.max() + 1, -1, "i4")
    remap[top] = np.arange(R)
    region = np.where(original >= 0, remap[np.maximum(original, 0)], -1)
    xx = np.zeros((C, W, W), "f8")
    xy = np.zeros((C, W, R), "f8")
    nn = np.zeros(C, "i8")
    ux = np.zeros((129, 129), "f8")
    uy = np.zeros((129, R), "f8")
    un = 0
    for ix, (b, v) in enumerate(batch_source("train", ids, keys, region)):
        cr, ns, sa, u, allp, recent, cats, cx, cc, reg = b
        yy, po = v
        good = sa >= 2
        us = np.column_stack([np.ones(good.sum(), "f4"), u[good]])
        ux += us.T @ us
        uy += us.T @ allp[good]
        un += len(us)
        group, y = targets(yy, cc, reg, po, ns.cumsum() - ns, ns)
        x = design(u, allp, recent, cats, group)
        label = group % C
        for c in np.unique(label):
            take = label == c
            xc = x[take]
            yc = y[take]
            xx[c] += xc.T @ xc
            xy[c] += xc.T @ yc
            nn[c] += take.sum()
        if ix % 40 == 0:
            print("regional choice", ix, nn.sum(), flush=True)
    total = nn.sum()
    U = np.linalg.solve(ux + un * 0.0003 * np.eye(129), uy)
    gx = xx.sum(0) / total
    gy = xy.sum(0) / total
    regm = 0.12 * np.diag(np.maximum(np.diag(gx), 0.003)) + 0.00015 * np.eye(W)
    globalw = np.linalg.solve(gx + regm, gy)
    ws = np.stack(
        [
            np.linalg.solve(
                (xx[c] + 7000 * gx) / (nn[c] + 7000) + regm,
                (xy[c] + 7000 * gy) / (nn[c] + 7000),
            )
            for c in range(C)
        ]
    )
    np.savez(
        OUT / "market-fit.npz",
        user=U.astype("f4"),
        globalw=globalw.astype("f4"),
        category=ws.astype("f4"),
        mapping=remap,
        regions=top,
    )
    rep = {
        "catalog_last_training_time": int(cutoff),
        "supervised_min_time": int(frame["timestamp"].to_numpy()[ids].min()),
        "source_feeds": len(ids),
        "same_category_click_contrasts": int(total),
        "user_tower_history_supervision": int(un),
        "supported_markets": R,
    }
    (OUT / "market.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(rep, flush=True)


def infer(split):
    state = dict(np.load(OUT / "market-fit.npz"))
    original = np.load(OUT / "region-id.npy")
    mapping = state["mapping"]
    region = np.where(original >= 0, mapping[np.maximum(original, 0)], -1)
    keys = np.load(OUT / "item-ids.npy", mmap_mode="r")
    f = pl.read_parquet(FLAT / split / "feeds.parquet")
    pred = np.lib.format.open_memmap(
        OUT / f"market-{split}.temp.npy",
        mode="w+",
        dtype="f4",
        shape=(int(f["M"].sum()), len(NAMES)),
    )
    for b, _ in batch_source(split, np.arange(len(f)), keys, region):
        cr, ns, sa, u, allp, recent, cats, cx, cc, reg = b
        g = np.repeat(np.arange(len(ns)), ns)
        group = g * C + cc
        good = reg >= 0
        if not good.any():
            continue
        ii = np.flatnonzero(good)
        r = reg[ii]
        unique, inv = np.unique(group[ii], return_inverse=True)
        ff, cat = np.divmod(unique, C)
        x = design(u, allp, recent, cats, unique)
        glob = x @ state["globalw"]
        own = np.empty_like(glob)
        users = np.empty_like(glob)
        hpred = np.empty_like(glob)
        for c in np.unique(cat):
            sub = cat == c
            w = state["category"][c]
            own[sub] = x[sub] @ w
            users[sub] = x[sub, 1:129] @ w[1:129]
            hpred[sub] = x[sub, 129:] @ w[129:]
        user = (np.column_stack([np.ones(len(u), "f4"), u]) @ state["user"])[g[ii], r]
        logits = own[inv, r]
        mean = np.bincount(inv, weights=logits) / np.maximum(np.bincount(inv), 1)
        pred[cr[ii]] = np.column_stack(
            [
                user,
                glob[inv, r],
                logits,
                state["category"][cc[ii], 0, r],
                hpred[inv, r],
                users[inv, r],
                logits - mean[inv],
                user * (1.0 - cx[ii]),
            ]
        )
    pred.flush()
    del pred
    (OUT / f"market-{split}.temp.npy").replace(OUT / f"market-{split}.npy")
    print(split, "regional preference ready", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", nargs="+", choices=["fit", "val", "test"])
    for s in p.parse_args().stage:
        fit_market() if s == "fit" else infer(s)
