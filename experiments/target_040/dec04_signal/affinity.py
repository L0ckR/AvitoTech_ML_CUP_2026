"""Fit user/history-to-item preference maps in the learned collaborative factor space."""

import argparse

import numpy as np
import polars as pl
from .competition import FLAT, load, normalized
from .collaborative import DISK, SEED, D
from .graph_features import Projector
from .semantic import bank, rows


def training_pairs(ids, co, counts, pos, labels):
    rng = np.random.default_rng(SEED)
    selected = []
    weights = []
    n = []
    for i in ids:
        idx = np.arange(co[i], co[i] + counts[i])
        y = labels[idx] > 0
        positive = idx[y]
        negative = idx[~y]
        if not len(positive) or not len(negative):
            n.append(0)
            continue
        negs = []
        w = []
        for p in positive:
            # Matched ranks protect the residual target from display order. A minority of uniform choices preserve range.
            ranks = pos[negative]
            r = pos[p]
            dist = np.abs(np.log1p(ranks.astype("f4")) - np.log1p(float(r)))
            match = negative[np.argpartition(dist, min(len(negative) - 1, 7))[:8]]
            negs.extend(rng.choice(match, 3, replace=True))
            w.extend([-0.25 / len(positive)] * 3)
            negs.append(rng.choice(negative))
            w.append(-0.25 / len(positive))
        selected.extend(np.r_[positive, negs])
        weights.extend([1.0 / len(positive)] * len(positive) + w)
        n.append(len(positive) + len(negs))
    return np.array(selected, "i8"), np.array(n, "i4"), np.array(weights, "f4")


def main(stage):
    learning = stage == "learn"
    split = "train" if learning else stage
    frame = pl.read_parquet(FLAT / split / "feeds.parquet")
    n, h, co, ho = [frame[x].to_numpy() for x in ("M", "H", "cand_off", "hist_off")]
    ids = np.load(DISK / "fit-fidx.npy") if learning else np.arange(len(n))
    if learning:
        ids = np.sort(np.random.default_rng(SEED).choice(ids, 262144, replace=False))
    proj = Projector()
    emb = bank(split)
    ci, cc, ce, hi, hc, he, ht, user = [
        load(split, f)
        for f in (
            "cand_item_id",
            "cand_category_id",
            "cand_emb_idx",
            "hist_item_id",
            "hist_category_id",
            "hist_emb_idx",
            "hist_event_type",
            "user_emb",
        )
    ]
    label = load(split, "cand_target") if learning else None
    pos = load(split, "cand_pos") if learning else None
    # User vector, recent intent, long-run intent, and high-intent event mean are separate query blocks.
    in_dim = 1 + 128 + 3 * D
    out_dim = 128 + D
    gram = np.zeros((in_dim, in_dim), "f8")
    cross = np.zeros((in_dim, out_dim), "f8")
    items_cov = np.zeros((out_dim, out_dim), "f8")
    seen = 0
    if not learning:
        saved = np.load(DISK / "affinity-fit.npz")
        coef = saved["coef"]
        whit = saved["whit"]
        pred = np.lib.format.open_memmap(
            DISK / (split + "-affinity.npy"), dtype="f4", mode="w+", shape=(len(ci), 6)
        )
    for offset in range(0, len(ids), 512):
        part = ids[offset : offset + 512]
        nh = np.minimum(h[part], 64)
        hr = rows(ho[part], nh)
        chosen, nc, w = (
            training_pairs(part, co, n, pos, label)
            if learning
            else (rows(co[part], n[part]), n[part], None)
        )
        ii = np.r_[ci[chosen], hi[hr]]
        cat = np.r_[cc[chosen], hc[hr]]
        ei = np.r_[ce[chosen], he[hr]]
        uq, inv = np.unique(ii, return_inverse=True)
        emb_index = np.full(len(uq), -1, "i4")
        np.maximum.at(emb_index, inv, ei)
        cats = np.zeros(len(uq), "i1")
        cats[inv] = cat
        _, vec, _ = proj.vectors(uq, cats, emb_index, emb)
        mix = vec[inv[: len(chosen)]]
        orig = normalized(emb[np.maximum(ce[chosen], 0)])
        orig[ce[chosen] < 0] = 0
        items = np.column_stack([mix, orig])
        hist_ids = inv[len(chosen) :]
        q = np.zeros((len(part), in_dim), "f4")
        q[:, 0] = 1
        q[:, 1:129] = normalized(user[part])
        hoff = 0
        for k, hh in enumerate(nh):
            ent = hist_ids[hoff : hoff + hh]
            events = ht[hr[hoff : hoff + hh]]
            hoff += hh
            if not len(ent):
                continue
            for j, selected in enumerate((ent[:7], ent, ent[events != 1])):
                if len(selected):
                    q[k, 129 + j * D : 129 + (j + 1) * D] = vec[selected].mean(0)
        if learning:
            mask = nc > 0
            targets = np.add.reduceat(
                items * w[:, None], np.cumsum(nc[mask]) - nc[mask], axis=0
            )
            q = q[mask]
            gram += q.T @ q
            cross += q.T @ targets
            items_cov += items.T @ items
            seen += len(items)
        else:
            u = q @ coef
            pref = u @ whit
            split_at = 129
            histq = q[:, split_at:] @ coef[split_at:]
            histp = histq @ whit
            for j, (query, item) in enumerate(
                (
                    (u[:, :D], mix),
                    (pref[:, :D], mix),
                    (pref[:, D:], orig),
                    (histp[:, :D], mix),
                    (histp[:, D:], orig),
                    (u[:, D:], orig),
                )
            ):
                pred[chosen, j] = np.einsum(
                    "ij,ij->i", np.repeat(query, nc, axis=0), item
                )
        if offset and offset % 32768 == 0:
            print(stage, offset, "/", len(ids), flush=True)
    if learning:
        gram /= len(ids)
        cross /= len(ids)
        items_cov /= seen
        e, rot = np.linalg.eigh(items_cov)
        whit = (rot @ np.diag(1.0 / np.sqrt(np.maximum(e, 0.0008))) @ rot.T).astype(
            "f4"
        )
        coef = np.linalg.solve(gram + 0.0005 * np.eye(len(gram)), cross).astype("f4")
        np.savez(DISK / "affinity-fit.npz", coef=coef, whit=whit, train_sample=ids)
        print("learned", len(ids), seen, flush=True)
    else:
        pred.flush()
        print(split, pred.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["learn", "val", "test"])
    main(p.parse_args().stage)
