"""Learn continuous item embeddings on short older buyer sessions, project to cold content."""

import argparse
import gc
import hashlib
import json
from os import environ
from pathlib import Path

import numba as nb
import numpy as np
import polars as pl
from scipy.sparse import coo_matrix
from sklearn.utils.sparsefuncs import inplace_csr_column_scale, inplace_csr_row_scale
from .competition import FLAT, load, normalized
from .semantic import bank

DISK = Path(
    environ.get(
        "AVITO_COLLAB_CACHE",
        "/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec04_signal_cache/collaborative",
    )
)
D = 64
W = 16
WINDOWS = 6
MAXLEN = WINDOWS * W
SEED = 20261204


def roster():
    frame = pl.read_parquet(FLAT / "train/feeds.parquet")
    N = len(frame)
    gen = np.random.default_rng(20261202)
    bounds = np.linspace(0, N, 65, dtype=np.int64)
    sizes = np.diff(np.linspace(0, 630242, 65, dtype=np.int64))
    start = [
        gen.integers(lo, hi - v + 1)
        for lo, hi, v in zip(bounds[:-1], bounds[1:], sizes)
    ]
    ids = np.concatenate([np.arange(s, s + v) for s, v in zip(start, sizes)])[:630241]
    banned = np.unique(
        np.concatenate(
            [
                pl.read_parquet(FLAT / s / "feeds.parquet", columns=["user_id"])[
                    "user_id"
                ].to_numpy()
                for s in ("val", "test")
            ]
        )
    )
    users = frame["user_id"].to_numpy()
    allowed = ids[~np.isin(users[ids], banned[banned > 0])]
    # Last available training snapshot per known buyer controls duplication of the same shortlist.
    skip = users[allowed] > 0
    reverse = allowed[skip][::-1]
    _, first = np.unique(users[reverse], return_index=True)
    chosen = np.sort(np.r_[reverse[first], allowed[~skip]])
    return frame, chosen


@nb.njit
def max_id(frame_id, co, counts, ho, sizes, ci, hi):
    mx = 0
    for i in frame_id:
        for j in range(ho[i], ho[i] + min(MAXLEN, sizes[i])):
            mx = max(mx, hi[j])
        for j in range(co[i], co[i] + counts[i]):
            mx = max(mx, ci[j])
    return mx


@nb.njit
def emit(
    ids,
    co,
    cn,
    ho,
    hn,
    ci,
    cc,
    ce,
    yy,
    hi,
    hc,
    he,
    ht,
    irow,
    doc,
    weight,
    content,
    category,
    df,
):
    l = 0
    for k, i in enumerate(ids):
        start = ho[i]
        head = k * (WINDOWS + 2)
        nh = min(MAXLEN, hn[i])
        for r in range(nh):
            at = start + r
            it = hi[at]
            if it <= 0:
                continue
            if he[at] >= 0:
                content[it] = he[at]
                category[it] = hc[at]
            # Repeated actions on the same listing in one document are capped.
            dup = False
            for u in range(r - r % W, r):
                if hi[start + u] == it:
                    dup = True
                    break
            if dup:
                continue
            strong = ht[at] != 1
            irow[l] = it
            doc[l] = head + r // W
            weight[l] = 2 if strong else 1
            df[it] += 1
            l += 1
            if r < 12:
                irow[l] = it
                doc[l] = head + WINDOWS
                weight[l] = 1
                df[it] += 1
                l += 1
            if strong and r < 48:
                irow[l] = it
                doc[l] = head + WINDOWS + 1
                weight[l] = 1
                df[it] += 1
                l += 1
        for at in range(co[i], co[i] + cn[i]):
            if yy[at] <= 0:
                continue
            it = ci[at]
            if it <= 0:
                continue
            if ce[at] >= 0:
                content[it] = ce[at]
                category[it] = cc[at]
            irow[l] = it
            doc[l] = head + WINDOWS
            weight[l] = 3
            df[it] += 1
            l += 1
    return l


def orthogonalize(x):
    # X typically has several million rows, so multiplications stay in float32.
    cov = (x.T @ x).astype("f8")
    eig, rot = np.linalg.eigh(cov)
    inv = rot @ np.diag(1 / np.sqrt(np.maximum(eig, 1.0e-10))) @ rot.T
    x[:] = x @ inv.astype("f4")
    return x


def basis(exclude_ids=None):
    DISK.mkdir(exist_ok=True, parents=True)
    frame, ids = roster()
    if exclude_ids is not None:
        users=frame["user_id"].to_numpy()
        omit=users[exclude_ids]
        ids=ids[~np.isin(ids,exclude_ids)&~np.isin(users[ids],omit[omit>0])]
        if np.intersect1d(ids,exclude_ids).size or np.intersect1d(users[ids][users[ids]>0],omit).size:
            raise ValueError("Graph basis shares a source feed or buyer with its ranker")
    co, cn, ho, hn = [frame[k].to_numpy() for k in ("cand_off", "M", "hist_off", "H")]
    ci, cc, ce, yy, hi, hc, he, ht = [
        load("train", k)
        for k in (
            "cand_item_id",
            "cand_category_id",
            "cand_emb_idx",
            "cand_target",
            "hist_item_id",
            "hist_category_id",
            "hist_emb_idx",
            "hist_event_type",
        )
    ]
    print("roster", len(ids), "feeds", cn[ids].sum(), "rows", flush=True)
    mx = max_id(ids, co, cn, ho, hn, ci, hi)
    count = int(
        np.minimum(hn[ids], MAXLEN).sum()
        + np.minimum(hn[ids], 12).sum()
        + np.minimum(hn[ids], 48).sum()
        + cn[ids].sum()
    )
    row = np.empty(count, "i4")
    doc = np.empty(count, "i4")
    weight = np.empty(count, "u1")
    df = np.zeros(mx + 1, "i4")
    content = np.full(mx + 1, -1, "i4")
    cat = np.zeros(mx + 1, "i1")
    l = emit(
        ids,
        co,
        cn,
        ho,
        hn,
        ci,
        cc,
        ce,
        yy,
        hi,
        hc,
        he,
        ht,
        row,
        doc,
        weight,
        content,
        cat,
        df,
    )
    print("edges", l, flush=True)
    hot = np.flatnonzero(df >= 4).astype("i4")
    freq = df[hot]
    item_emb = content[hot]
    categories = cat[hot]
    del content, cat
    df[:] = -1
    df[hot] = np.arange(len(hot), dtype="i4")
    r = df[row[:l]]
    keep = r >= 0
    mat = coo_matrix(
        (weight[:l][keep].astype("f4"), (r[keep], doc[:l][keep])),
        shape=(len(hot), len(ids) * (WINDOWS + 2)),
        dtype="f4",
    ).tocsr()
    del df, r, row, doc, weight, keep
    gc.collect()
    mat.sum_duplicates()
    np.sqrt(mat.data, out=mat.data)
    wd = np.asarray(mat.sum(0)).ravel()
    wi = np.asarray(mat.sum(1)).ravel()
    inplace_csr_column_scale(mat, 1 / np.sqrt(np.maximum(wd, 1)))
    inplace_csr_row_scale(mat, 1 / np.sqrt(np.maximum(wi, 1)))
    trans = mat.T.tocsr()
    print("matrix", mat.shape, mat.nnz, flush=True)
    # Initial span receives both continuous content and an independent random basis.
    rng = np.random.default_rng(SEED)
    z = np.empty((len(hot), D), "f4")
    vectors = bank("train")
    proj = rng.normal(size=(128, D // 2)).astype("f4") / np.sqrt(128.0)
    for i in range(0, len(hot), 32000):
        sl = slice(i, i + 32000)
        good = item_emb[sl] >= 0
        x = normalized(vectors[np.maximum(item_emb[sl], 0)])
        x[~good] = 0
        z[sl, : D // 2] = x @ proj
        z[sl, D // 2 :] = rng.normal(size=(len(x), D // 2)).astype("f4") / 8
    orthogonalize(z)
    # Drop the stationary direction after each orthogonal iteration.
    trivial = np.sqrt(wi)
    trivial /= np.linalg.norm(trivial)
    for p in range(4):
        updates = np.empty_like(z)
        for j in range(0, D, 16):
            block = z[:, j : j + 16].copy()
            temp = trans @ block
            updates[:, j : j + 16] = mat @ temp
            del temp
        z = updates
        z -= np.outer(trivial, trivial @ z)
        orthogonalize(z)
        print("factor pass", p + 1, flush=True)
    # Diagonalize within the learned subspace, undo excess whitening through sqrt eigenweights.
    a = trans @ z
    eig, rot = np.linalg.eigh((a.T @ a).astype("f8"))
    del a, mat, trans
    z = z @ (rot[:, ::-1] * np.sqrt(np.maximum(eig[::-1], 1.0e-7))).astype("f4")
    z = normalized(z * np.sqrt(len(z)))
    path = DISK / "basis.npz"
    np.savez(path, ids=hot, frequency=freq, emb_idx=item_emb, categories=categories)
    np.save(DISK / "latent.npy", z.astype("f2"))
    np.save(DISK / "fit-fidx.npy", ids)
    (DISK / "receipt.json").write_text(
        json.dumps(
            {
                "feeds": len(ids),
                "candidate_rows": int(cn[ids].sum()),
                "edges": l,
                "items": len(hot),
                "train_fidx_sha256": hashlib.sha256(ids.astype("<i8")).hexdigest(),
                "dimensions": D,
                "window_events": W,
                "history_limit": MAXLEN,
                "subspace_passes": 4,
                "roster": "common 630241 fidx, excluding evaluation users, one last snapshot per identified buyer",
                "initialization": "raw item content random projection and independent gaussian, 32 coordinates each",
                "top_eigenvalues": eig[::-1].tolist(),
            },
            indent=2,
        )
        + "\n"
    )
    print("basis saved", len(hot), flush=True)


def regress_input(x, r):
    return np.column_stack(
        [np.ones(len(x), "f4"), x, np.maximum(0, (x @ r) * 3.0)]
    ).astype("f4")


def cold():
    b = np.load(DISK / "basis.npz")
    eid = b["emb_idx"]
    cat = b["categories"]
    freq = b["frequency"]
    ids = b["ids"]
    z = np.load(DISK / "latent.npy", mmap_mode="r")
    gen = np.random.default_rng(SEED)
    valid = np.flatnonzero(eid >= 0)
    sample = gen.choice(valid, min(900000, len(valid)), replace=False)
    vectors = bank("train")
    r = gen.normal(size=(128, 192)).astype("f4") / np.sqrt(128.0)
    weights = np.zeros((54, 1 + 128 + 192, D), "f4")
    cos = []
    for c in np.unique(cat[sample]):
        take = sample[cat[sample] == c]
        train = take[(ids[take] % 13) != 0]
        test = take[(ids[take] % 13) == 0]
        if len(train) < 30:
            continue
        gram = np.eye(weights.shape[1], dtype="f8") * 5.0
        xy = np.zeros((weights.shape[1], D), "f8")
        for l in range(0, len(train), 12000):
            ix = train[l : l + 12000]
            x = regress_input(normalized(vectors[eid[ix]]), r)
            y = z[ix].astype("f4")
            sw = np.sqrt(np.minimum(freq[ix], 20) / 10).astype("f4")
            x *= sw[:, None]
            y *= sw[:, None]
            gram += x.T @ x
            xy += x.T @ y
        weights[c] = np.linalg.solve(gram, xy).astype("f4")
        if len(test):
            pred = regress_input(normalized(vectors[eid[test]]), r) @ weights[c]
            pred /= np.maximum(np.linalg.norm(pred, axis=1, keepdims=True), 0.0001)
            cos.extend(np.einsum("ij,ij->i", pred, z[test].astype("f4")))
    np.savez(DISK / "cold.npz", random=r, weights=weights)
    print(
        "cold projection held-out item cosine",
        float(np.mean(cos)),
        len(cos),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["basis", "cold"])
    args = parser.parse_args()
    globals()[args.stage]()
