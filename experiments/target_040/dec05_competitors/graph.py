"""Find within-slate cosine neighbours and a category-matched placebo graph."""

import json
import numpy as np
from ..dec04_ensemble.mixer import HOST, layout
from ..dec04_signal.competition import load, normalized
from ..dec04_signal.semantic import bank

OUT = HOST / "dec05_competitors"
K = 6


def graph(split):
    t, off, n, g = layout(split)
    cc = load(split, "cand_category_id")
    ci = load(split, "cand_emb_idx")
    emb = bank(split)
    m = int(n.sum())
    tmp = OUT / f"{split}-graph.partial.npy"
    dtype = np.dtype(
        [("local", "<u2", (K,)), ("placebo", "<u2", (K,)), ("sim", "<f2", (K,))]
    )
    edges = np.lib.format.open_memmap(tmp, mode="w+", dtype=dtype, shape=(m,))
    if n.max() >= 65535:
        raise ValueError("Local graph index overflow")
    rng = np.random.default_rng(433917)
    total = 0
    varied = 0
    for i, (start, count) in enumerate(zip(off, n)):
        sl = slice(start, start + count)
        idx = ci[sl]
        cat = cc[sl]
        x = normalized(emb[np.maximum(0, idx)])
        good = idx >= 0
        sim = x @ x.T
        sim[~good] = -2
        sim[:, ~good] = -2
        np.fill_diagonal(sim, -2)
        kk = min(int(count) - 1, K)
        if kk < 1:
            raise ValueError("At least two candidates required")
        near = np.argpartition(-sim, kk - 1, axis=1)[:, :kk]
        val = np.take_along_axis(sim, near, axis=1)
        perm = np.argsort(-val, axis=1, kind="stable")
        near = np.take_along_axis(near, perm, axis=1)
        val = np.take_along_axis(val, perm, axis=1)
        # Permute endpoints separately for each receiving node's category. The placebo
        # retains the true neighbour's category, edge strength and rank, while breaking identity.
        shadow = np.empty_like(near)
        for c in np.unique(cat):
            nodes = np.flatnonzero(cat == c)
            random_order = rng.permutation(nodes)
            mapped = np.roll(random_order, 1)
            roll = np.empty(count, dtype="i4")
            roll[random_order] = mapped
            mask = cat[near] == c
            a, b = np.where(mask)
            shadow[a, b] = roll[near[a, b]]
            self_edge = shadow[a, b] == a
            if self_edge.any():
                aa, bb = a[self_edge], b[self_edge]
                shadow[aa, bb] = (
                    roll[shadow[aa, bb]] if len(nodes) > 1 else near[aa, bb]
                )
        local = np.zeros((count, K), "u2")
        placebo = np.zeros_like(local)
        similarity = np.full((count, K), -2, "f2")
        local[:, :kk] = near
        placebo[:, :kk] = shadow
        similarity[:, :kk] = val
        ok = val > -0.999
        varied += int(((shadow != near) & ok).sum())
        total += int(ok.sum())
        edges["local"][sl] = local
        edges["placebo"][sl] = placebo
        edges["sim"][sl] = similarity
        if not i % 5000:
            print(split, i, len(n), flush=True)
    del edges
    tmp.replace(OUT / f"{split}-graph.npy")
    print(split, "shuffled valid endpoints", varied, total, flush=True)
    return dict(
        feeds=len(t), rows=m, k=K, valid_edges=total, changed_placebo_endpoints=varied
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    rec = {s: graph(s) for s in ("val", "test")}
    (OUT / "graph.json").write_text(json.dumps(rec, indent=2) + "\n")
