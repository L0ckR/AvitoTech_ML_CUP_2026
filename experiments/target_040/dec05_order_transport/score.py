"""Transfer historical position residuals between semantically similar offers in retrieved sets."""

import argparse
import json
from functools import lru_cache
from time import monotonic
import lightgbm as lgb
import numba as nb
import numpy as np
import polars as pl
from ..dec04_signal.competition import FLAT, load, normalized
from ..dec04_signal.semantic import bank, rows
from ..dec05_item_motion.features import joined
from .retrieve import OUT, TOP_MULTI, half, loadcat

BASE_COLS = (
    "scalar_position",
    "item_prior",
    "log_item_count",
    "user_cosine",
    "category_fraction",
)
SUPPORT = (
    "retrieved",
    "anchor_count",
    "close_semantic",
    "in_category",
    "shopper_cosine",
)
TRANSFER = (
    "residual_soft",
    "residual_sharp",
    "residual_category",
    "rank_soft",
    "rank_category",
    "residual_buyer",
    "residual_confident",
)


def pct(x):
    n = len(x)
    order = np.argsort(x, kind="stable")
    xx = x[order]
    starts = np.r_[0, np.flatnonzero(xx[1:] != xx[:-1]) + 1]
    end = np.r_[starts[1:], n]
    ans = np.empty(n, "f4")
    ans[order] = np.repeat(((starts + end) / n) - 1, end - starts)
    return ans


@nb.njit
def add_levels(x, extras, off):
    for i in range(len(off) - 1):
        a, b = off[i], off[i + 1]
        size = b - a
        for k in range(6):
            v = x[a:b, k]
            order = np.argsort(v)
            s = 0
            mu = v.mean()
            scale = np.maximum(0.00001, v.std())
            extras[a:b, k + 6] = np.clip((v - mu) / scale, -5.0, 5.0)
            while s < size:
                e = s + 1
                while e < size and v[order[e]] == v[order[s]]:
                    e += 1
                for j in range(s, e):
                    extras[a + order[j], k] = (s + e) / size - 1
                s = e
        for r in range(a, b):
            c = x[r, 6]
            count = 0
            stronger = 0
            eq = 0
            for j in range(a, b):
                if x[j, 6] == c:
                    count += 1
                    if x[j, 5] < x[r, 5]:
                        stronger += 1
                    elif x[j, 5] == x[r, 5]:
                        eq += 1
            extras[r, 12] = count / size
            extras[r, 13] = (2 * stronger + eq) / count - 1


def assemble(split):
    roster = np.load(OUT / "roster.npz")
    batch = split == "source"
    raw = "train" if batch else split
    ids = loadcat("source-feed-indices")[roster["source_docs"]] if batch else None
    frame = pl.read_parquet(FLAT / raw / "feeds.parquet")
    f = frame[ids] if batch else frame
    n = f["M"].to_numpy()
    off = np.r_[0, np.cumsum(n, dtype="i8")]
    rr = rows(f["cand_off"].to_numpy(), n) if batch else slice(None)
    cid = load(raw, "cand_item_id")[rr]
    ei = load(raw, "cand_emb_idx")[rr]
    unique, inv = np.unique(ei, return_inverse=True)
    emb = bank(raw)[unique.clip(0)]
    emb[unique < 0] = 0
    user = normalized(load(raw, "user_emb")[ids] if batch else load(raw, "user_emb"))
    cat = load(raw, "cand_category_id")[rr]
    pos = load(raw, "cand_pos")[rr] if batch else None
    np.save(OUT / f"{split}-emb.npy", emb)
    np.save(OUT / f"{split}-inv.npy", inv.astype("i4"))
    np.save(OUT / f"{split}-cid.npy", cid)
    np.save(OUT / f"{split}-cat.npy", cat)
    np.save(OUT / f"{split}-u.npy", user)
    np.save(OUT / f"{split}-off.npy", off)
    base = np.empty((len(cid), 10), "f4")
    extra = np.empty((len(cid), 14), "f4")
    g = np.repeat(np.arange(len(n), dtype="i4"), n)
    for i in range(5):
        base[:, i] = np.nan_to_num(
            load(raw, f"cand_f{i + 1}")[rr], nan=0.0, posinf=0.0, neginf=0.0
        )
    for j in range(0, len(cid), 30000):
        sel = slice(j, j + 30000)
        ve = emb[inv[sel]].astype("f4")
        length = np.maximum(np.linalg.norm(ve, axis=1), 1.0)
        base[sel, 5] = np.einsum("ij,ij->i", ve, user[g[sel]]) / length
        base[sel, 9] = np.log1p(length)
    base[:, 6] = cat
    base[:, 7] = np.log1p(n)[g]
    base[:, 8] = np.log1p(f["H"].to_numpy())[g]
    add_levels(base, extra, off)
    x = np.column_stack([base, extra])
    del extra, base, emb, inv
    if batch:
        y = np.empty(len(cid), "f4")
        for a, b in zip(off[:-1], off[1:]):
            y[a:b] = -pct(pos[a:b])
        np.save(OUT / "source-rank.npy", y)
        loc = np.searchsorted(roster["source_docs"], roster["teacher"])
        train = np.repeat(np.isin(np.arange(len(n)), loc), n)
        model = lgb.train(
            dict(
                objective="regression",
                learning_rate=0.07,
                num_leaves=31,
                min_data_in_leaf=200,
                max_bin=63,
                feature_fraction=1.0,
                verbosity=-1,
                num_threads=2,
                deterministic=True,
                force_col_wise=True,
                seed=27626,
            ),
            lgb.Dataset(x[train], label=y[train], weight=(1 / np.sqrt(n))[g[train]]),
            num_boost_round=110,
        )
        model.save_model(str(OUT / "scalar-model.txt"))
    else:
        model = lgb.Booster(model_file=str(OUT / "scalar-model.txt"))
    pred = model.predict(x, num_threads=2).astype("f4")
    np.save(OUT / f"{split}-scalar.npy", pred)
    key = joined(cid, loadcat("item-ids"))
    df = np.load(OUT / "df.npy", mmap_mode="r")
    pr = np.load(OUT / "item-prior.npy", mmap_mode="r")
    take = np.maximum(key, 0)
    ctrl = np.column_stack(
        [
            pred,
            np.where(key >= 0, pr[take], 0),
            np.log1p(np.where(key >= 0, df[take], 0)),
            x[:, 5],
            x[:, 22],
        ]
    ).astype("f4")
    np.save(OUT / f"{split}-base.npy", ctrl)
    print("packed", split, len(n), len(cid), len(unique), flush=True)


def read(split, k):
    return np.load(OUT / f"{split}-{k}.npy", mmap_mode="r")


def permuted(cat, item, feed):
    key = item.astype("u8") * np.uint64(11400714819323198485) ^ np.uint64(
        int(feed) * 7919
    )
    order = np.lexsort((key, cat))
    cats = cat[order]
    off = np.r_[0, np.flatnonzero(cats[:-1] != cats[1:]) + 1]
    last = np.r_[off[1:] - 1, len(order) - 1]
    nxt = np.roll(order, -1)
    nxt[last] = order[off]
    ans = np.empty_like(order)
    ans[order] = nxt
    return ans


def donor_features(queries, cats, emb, dc, vals):
    sim = queries @ emb.T
    near = sim.max(1)
    same = cats[:, None] == dc[None, :]
    present = same.any(1)
    w = np.exp(12 * (sim - near[:, None]))
    w /= w.sum(1, keepdims=True)
    sharp = w * w * w
    sharp /= sharp.sum(1, keepdims=True)
    maxsam = np.where(same, sim, -2.0).max(1)
    sc = np.exp(16 * (np.where(same, sim, -2.0) - maxsam[:, None])) * same
    sc /= sc.sum(1, keepdims=True).clip(min=1e-8)
    # The donor columns are real residual, permuted residual, real rank and its matching permutation.
    broad = w @ vals
    hard = sharp @ vals[:, :2]
    local = sc @ vals
    r = np.stack(
        [
            broad[:, :2],
            hard,
            local[:, :2],
            broad[:, 2:],
            local[:, 2:],
            broad[:, :2],
            broad[:, :2] * np.clip((near - 0.3) * 2, 0, 1)[:, None],
        ],
        axis=1,
    )
    return near, present, r


def process(split):
    roster = np.load(OUT / "roster.npz")
    source = roster["source_docs"]
    held = roster["held"]
    doc_off, doc_e, doc_ix, doc_cat, doc_item, doc_user, rank, pred = [
        read("source", k)
        for k in ("off", "emb", "inv", "cat", "cid", "u", "rank", "scalar")
    ]

    @lru_cache(maxsize=4096)
    def donor(d):
        z = np.searchsorted(source, d)
        a, b = doc_off[z : z + 2]
        item = doc_item[a:b]
        cat = doc_cat[a:b]
        v = rank[a:b]
        res = v - pred[a:b]
        res = res - res.mean()
        return (
            normalized(doc_e[doc_ix[a:b]]),
            cat,
            item,
            doc_user[z],
            np.column_stack([res, v]),
        )

    if split == "held":
        loc = np.searchsorted(source, held)
        off = doc_off
        qind = loc
        mat, ix, cat, cid, u = doc_e, doc_ix, doc_cat, doc_item, doc_user
    else:
        off, mat, ix, cat, cid, u = [
            read(split, k) for k in ("off", "emb", "inv", "cat", "cid", "u")
        ]
        qind = np.arange(len(off) - 1)
    nh = np.load(OUT / f"{split}-neighbors.npz")
    doc, match, weight = [nh[k] for k in ("docs", "match", "weights")]
    qn = off[qind + 1] - off[qind]
    qo = np.r_[0, qn.cumsum()]
    width = len(SUPPORT) + 2 * len(TRANSFER)
    output = np.zeros((qo[-1], 2 * width), "f4")
    counts = dict(donor_target_rows=0, exact_ids_removed=0, other_rows=0, permuted=0)
    tm = monotonic()
    for i, z in enumerate(qind):
        t = slice(off[z], off[z + 1])
        current = cid[t]
        ids = half(current)
        qemb = normalized(mat[ix[t]])
        cc = cat[t]
        for side in range(2):
            sel = np.flatnonzero(ids == side)
            if not len(sel):
                continue
            for group, ks in enumerate(
                (range(TOP_MULTI), range(TOP_MULTI, doc.shape[2]))
            ):
                accum = np.zeros((len(sel), width), "f4")
                total = 0.0
                uw = 0.0
                for k in ks:
                    d = doc[i, side, k]
                    if d < 0:
                        continue
                    emb, dc, item, du, values = donor(int(d))
                    ok = ~np.isin(item, current)
                    counts["exact_ids_removed"] += int((~ok).sum())
                    counts["other_rows"] += int(ok.sum())
                    if not ok.any():
                        continue
                    allowed = values[ok]
                    q = permuted(dc[ok], item[ok], int(d))
                    perm = np.column_stack(
                        [allowed[:, 0], allowed[q, 0], allowed[:, 1], allowed[q, 1]]
                    )
                    counts["permuted"] += int((allowed[:, 0] != allowed[q, 0]).sum())
                    near, present, terms = donor_features(
                        qemb[sel], cc[sel], emb[ok], dc[ok], perm
                    )
                    user_cos = u[z] @ du
                    w = float(weight[i, side, k])
                    wu = np.exp(4 * user_cos)
                    uw += w * wu
                    terms[:, 5, :] *= wu
                    evidence = np.column_stack(
                        [
                            np.ones(len(sel)),
                            np.repeat(match[i, side, k], len(sel)),
                            near,
                            present,
                            np.repeat(user_cos, len(sel)),
                            terms[:, :, 0],
                            terms[:, :, 1],
                        ]
                    )
                    accum += w * evidence
                    total += w
                    counts["donor_target_rows"] += len(sel)
                if total:
                    accum /= total
                    accum[:, [len(SUPPORT) + 5, len(SUPPORT) + len(TRANSFER) + 5]] *= (
                        total / uw
                    )
                    output[qo[i] + sel, group * width : (group + 1) * width] = accum
        if i % 8000 == 0:
            print(split, i, len(qind), round(monotonic() - tm, 1), flush=True)
    np.save(OUT / f"{split}-features.npy", output)
    (OUT / f"{split}-transfer.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(split, counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("assemble", "process"))
    p.add_argument("split", nargs="+")
    a = p.parse_args()
    func = assemble if a.stage == "assemble" else process
    for s in a.split:
        func(s)
