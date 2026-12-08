"""Predict within-category embedding residuals from strictly preceding interaction sequences."""

import argparse
import hashlib
import json
from pathlib import Path

import numba as nb
import numpy as np
import polars as pl
from experiments.target_040.dec04_signal.collaborative import DISK, SEED
from experiments.target_040.dec04_signal.competition import FLAT, load, normalized
from experiments.target_040.dec04_signal.semantic import bank

HOST = Path("/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026")
OUT = HOST / "dec04_transition"
WITHIN = False
CAT = 54
DIM = 48
CONTEXT = 12
POSITIONS = (0, 7, 14, 21, 28, 35, 42, 49)
WIDTH = 3 * DIM
NAMES = tuple(
    f"{response}_{x}"
    for response in ("all", "high_intent")
    for x in ("cosine", "mahalanobis", "likelihood", "within_category")
)


@nb.njit
def windows(ids, ho, nh, items, ei, cat, train, within, candidate_category):
    stride = len(POSITIONS) if train else 1
    ctx = np.full((stride * len(ids), CONTEXT), -1, np.int64)
    targets = np.full(len(ctx), -1, np.int64)
    n = 0
    for i in ids:
        h = nh[i]
        start = ho[i]
        for j in range(stride):
            t = POSITIONS[j] if train else -1
            if train and (h <= t + 1 or ei[start + t] < 0):
                continue
            used = 0
            is_repeat = False
            expected = cat[start + t] if train else candidate_category
            for k in range(t + 1, min(h, t + 1 + (128 if within else 48))):
                row = start + k
                if ei[row] < 0 or items[row] <= 0:
                    continue
                if within and cat[row] != expected:
                    continue
                duplicate = False
                for a in range(used):
                    if items[row] == items[ctx[n, a]]:
                        duplicate = True
                        break
                if duplicate:
                    continue
                if train and items[row] == items[start + t]:
                    is_repeat = True
                    break
                ctx[n, used] = row
                used += 1
                if used == CONTEXT:
                    break
            if train and (is_repeat or used < 2):
                ctx[n, :] = -1
                continue
            targets[n] = start + t if train else i
            n += 1
    return ctx[:n], targets[:n]


def moments(ids, h, starts, idx, cat, emb):
    sums = np.zeros((CAT, 128), "f8")
    n = np.zeros(CAT, "i8")
    gram = np.zeros((128, 128), "f8")
    for p in range(0, len(ids), 2048):
        fs = ids[p : p + 2048]
        for t in (0, 7, 21, 42):
            rs = starts[fs[h[fs] > t]] + t
            rs = rs[idx[rs] >= 0]
            if not len(rs):
                continue
            x = normalized(emb[idx[rs]])
            cs = cat[rs]
            for k in np.unique(cs):
                sub = x[cs == k]
                n[k] += len(sub)
                sums[k] += sub.sum(0, dtype="f8")
            gram += x.T @ x
    mu = sums / np.maximum(n, 1)[:, None]
    cov = (gram - (mu * n[:, None]).T @ mu) / n.sum()
    eg, rot = np.linalg.eigh(cov)
    basis = rot[:, -DIM:].astype("f4")
    projected = (mu @ basis).astype("f4")
    return basis, projected, n, float(eg[-DIM:].sum() / eg.sum())


class Rows:
    def __init__(self, split):
        f = pl.read_parquet(FLAT / split / "feeds.parquet")
        self.starts = f["hist_off"].to_numpy()
        self.nh = f["H"].to_numpy()
        self.idx = load(split, "hist_emb_idx")
        self.cat = load(split, "hist_category_id")
        self.kind = load(split, "hist_event_type")
        self.item = load(split, "hist_item_id")
        self.emb = bank(split)
        self.n = f["M"].to_numpy()
        self.co = f["cand_off"].to_numpy()

    def batch(self, fs, train, basis, means, candidate_category=-1):
        c, targets = windows(
            fs,
            self.starts,
            self.nh,
            self.item,
            self.idx,
            self.cat,
            train,
            WITHIN,
            candidate_category,
        )
        good = c >= 0
        # The same earlier event can appear in several contexts. Project each distinct embedding once.
        valid = c[good]
        allrows = np.r_[valid, targets] if train else valid
        u, inv = np.unique(self.idx[allrows], return_inverse=True)
        vv = normalized(self.emb[u]) @ basis
        v = vv[inv] - means[self.cat[allrows]]
        coords = np.zeros((len(c), CONTEXT, DIM), "f4")
        coords[good] = v[: len(valid)]
        norm = np.maximum(
            np.stack(
                (good[:, :1].sum(1), good[:, 1:4].sum(1), good[:, 4:].sum(1)), axis=1
            ),
            1,
        )
        ctx = np.concatenate(
            [
                coords[:, :1].sum(1) / norm[:, 0, None],
                coords[:, 1:4].sum(1) / norm[:, 1, None],
                coords[:, 4:].sum(1) / norm[:, 2, None],
            ],
            axis=1,
        ).astype("f4")
        return ctx, targets, v[len(valid) :]


def matrices(xdim):
    return (
        np.zeros((2, CAT, xdim, xdim), "f8"),
        np.zeros((2, CAT, xdim, DIM), "f8"),
        np.zeros((2, CAT, DIM, DIM), "f8"),
        np.zeros((2, CAT), "i8"),
    )


def fit():
    OUT.mkdir(exist_ok=True, parents=True)
    old = np.load(DISK / "fit-fidx.npy")
    ids = np.sort(
        np.random.default_rng(SEED + 22).choice(
            old, min(393216, len(old)), replace=False
        )
    )
    np.save(OUT / "source-feed-indices.npy", ids)
    data = Rows("train")
    basis, means, means_count, ev = moments(
        ids, data.nh, data.starts, data.idx, data.cat, data.emb
    )
    xx, xy, yy, num = matrices(WIDTH)
    print("basis", len(ids), means_count.sum(), "explained", ev, flush=True)
    for p in range(0, len(ids), 1024):
        ctx, t, y = data.batch(ids[p : p + 1024], True, basis, means)
        cc = data.cat[t]
        strong = data.kind[t] != 1
        for model, condition in enumerate((np.ones(len(t), bool), strong)):
            pick = np.flatnonzero(condition)
            # Sorting once removes a scan over all rows inside each category.
            order = pick[np.argsort(cc[pick], kind="stable")]
            counts = np.bincount(cc[order], minlength=CAT)
            off = 0
            for cat in np.flatnonzero(counts):
                stop = off + counts[cat]
                rr = order[off:stop]
                cx = ctx[rr]
                target = y[rr]
                xx[model, cat] += cx.T @ cx
                xy[model, cat] += cx.T @ target
                yy[model, cat] += target.T @ target
                num[model, cat] += len(rr)
                off = stop
        if p % 65536 == 0:
            print("seq", p, num.sum(1), flush=True)
    weight = np.empty_like(xy, dtype="f4")
    baseline_prec = np.empty_like(yy, dtype="f4")
    resid_prec = np.empty_like(yy, dtype="f4")
    log_ratio = np.empty_like(num, dtype="f4")
    for m in range(2):
        N = num[m].sum()
        # A shared estimate supplies 8k pseudo-transitions in every category, including unseen ones.
        gxx, gxy, gyy = [z[m].sum(0) / N for z in (xx, xy, yy)]
        for c in range(CAT):
            norm = num[m, c] + 8000.0
            cx = (xx[m, c] + 8000 * gxx) / norm
            cy = (yy[m, c] + 8000 * gyy) / norm
            cross = (xy[m, c] + 8000 * gxy) / norm
            ridge = 0.04 * cx.trace() / len(cx)
            w = np.linalg.solve(cx + np.eye(len(cx)) * ridge, cross)
            residual = cy - cross.T @ w - w.T @ cross + w.T @ cx @ w
            yp = cy + 0.12 * np.eye(DIM) * cy.trace() / DIM
            rp = residual + 0.12 * np.eye(DIM) * cy.trace() / DIM
            weight[m, c] = w
            baseline_prec[m, c] = np.linalg.inv(yp)
            resid_prec[m, c] = np.linalg.inv(rp)
            log_ratio[m, c] = 0.5 * (
                np.linalg.slogdet(yp)[1] - np.linalg.slogdet(rp)[1]
            )
    np.savez(
        OUT / "model.npz",
        basis=basis,
        means=means,
        w=weight,
        prior=baseline_prec,
        prec=resid_prec,
        logdet=log_ratio,
        num=num,
    )
    report = dict(
        source_feed_count=len(ids),
        preselected_pool=len(old),
        roster_sha256=hashlib.sha256(ids.astype("<i8")).hexdigest(),
        history_moment_events=int(means_count.sum()),
        explained_variance=ev,
        target_transitions=int(num[0].sum()),
        high_intent_transitions=int(num[1].sum()),
        features=NAMES,
    )
    (OUT / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


def infer(split):
    data = Rows(split)
    with np.load(OUT / "model.npz") as saved:
        state = {name: saved[name] for name in saved.files}
    basis, means = state["basis"], state["means"]
    index = load(split, "cand_emb_idx")
    cats = load(split, "cand_category_id")
    dest = np.lib.format.open_memmap(
        OUT / f"{split}-features.temp.npy",
        mode="w+",
        dtype="f4",
        shape=(len(index), len(NAMES)),
    )
    for p in range(0, len(data.n), 192):
        ids = np.arange(p, min(p + 192, len(data.n)))
        if not WITHIN:
            x, _, _ = data.batch(ids, False, basis, means)
        ii = np.arange(data.co[p], data.co[ids[-1]] + data.n[ids[-1]])
        g = np.repeat(np.arange(len(ids)), data.n[ids])
        good = index[ii] >= 0
        if not good.any():
            continue
        ii = ii[good]
        g = g[good]
        cs = cats[ii]
        y = normalized(data.emb[index[ii]]) @ basis - means[cs]
        z = np.zeros((len(ii), len(NAMES)), "f4")
        for cat in np.unique(cs):
            sub = np.flatnonzero(cs == cat)
            local, inv = np.unique(g[sub], return_inverse=True)
            yy = y[sub]
            if WITHIN:
                context, _, _ = data.batch(ids[local], False, basis, means, cat)
            else:
                context = x[local]
            for m in range(2):
                pred = context @ state["w"][m, cat]
                prec = state["prec"][m, cat]
                d1 = pred @ prec
                pp = np.einsum("ij,ij->i", d1, pred)
                cross = np.einsum("ij,ij->i", yy, d1[inv])
                dot = np.einsum("ij,ij->i", yy, pred[inv])
                yn = np.sqrt(np.einsum("ij,ij->i", yy, yy))
                pn = np.sqrt(np.einsum("ij,ij->i", pred, pred))
                cos = dot / np.maximum(yn * pn[inv], 0.001)
                yterm = 0.5 * np.einsum(
                    "ij,ij->i", yy @ (state["prior"][m, cat] - prec), yy
                )
                corrected = cross + yterm
                ll = corrected - 0.5 * pp[inv] + state["logdet"][m, cat]
                z[sub, 4 * m : 4 * m + 4] = np.column_stack([cos, cross, ll, corrected])
            if WITHIN:
                z[sub[~np.any(context, axis=1)[inv]]] = 0.0
        dest[ii] = z
    dest.flush()
    del dest
    (OUT / f"{split}-features.temp.npy").replace(OUT / f"{split}-features.npy")
    print(split, "finished", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stages", nargs="+", choices=["fit", "val", "test"])
    p.add_argument(
        "--within",
        action="store_true",
        help="Use older events matching the category of the target listing.",
    )
    args = p.parse_args()
    if args.within:
        WITHIN = True
        OUT = OUT / "category"
    for stage in args.stages:
        fit() if stage == "fit" else infer(stage)
