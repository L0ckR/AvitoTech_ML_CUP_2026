"""Frozen E125 item/user coordinates and similarities in all fifteen trained E125 metric spaces."""

import json
from time import monotonic
import numpy as np
import torch
from ..dec04_ensemble.mixer import C, HOST, layout
from ..dec04_signal.competition import load, normalized
from ..dec04_signal.semantic import bank

OUT = HOST / "dec05_e125_teacher"
SOURCE = C / "dec04_neural/e125-checkpoints"


def extract(split):
    path = OUT / f"{split}-tokens.npy"
    if path.exists():
        return
    f, off, n, g = layout(split)
    state = torch.load(SOURCE / "selected.pt", weights_only=True, map_location="cpu")
    w = {k: v.detach().numpy() for k, v in state.items()}
    emb = np.array(bank(split))
    ix = load(split, "cand_emb_idx")
    hx = load(split, "hist_emb_idx")
    h_off = f["hist_off"].to_numpy()
    hh = f["H"].to_numpy()
    user = normalized(load(split, "user_emb"))
    views = np.zeros((len(n), 3, 128), "f4")
    for i, (start, count) in enumerate(zip(h_off, hh)):
        ids = hx[start : start + min(count, 48)]
        if not len(ids):
            continue
        x = normalized(emb[np.maximum(ids, 0)])
        x[ids < 0] = 0
        # The flattened history is ordered most recent first.
        views[i, 0] = x[0]
        views[i, 1] = x[:8].mean(0)
        views[i, 2] = np.average(
            x, weights=1 / np.sqrt(1 + np.arange(len(ids))), axis=0
        )
    views = unit(views)
    views = np.concatenate([user[:, None, :], views], axis=1)
    item_w = w["ranker.item.weight"].T.copy()
    item_b = w["ranker.item.bias"]
    user_w = w["ranker.user.weight"].T.copy()
    user_b = w["ranker.user.bias"]
    usr = user @ user_w + user_b
    hist = views[:, 2] @ item_w + item_b
    proj = [w[f"ranker.sim.proj.{j}.weight"].T.copy() for j in range(15)]
    pv = [unit(views @ W) for W in proj]
    src = np.load(SOURCE / f"source-{split}.npy")
    # The first column audits row alignment; the second is a raw user similarity.
    width = 2 + 128 * 2 + 4 * (len(proj) + 1)
    output = np.empty((len(src), width), "f2")
    t = monotonic()
    for b in range(0, len(n), 96):
        ns = n[b : b + 96]
        rows = slice(off[b], off[b] + ns.sum())
        ids = ix[rows]
        owner = g[rows]
        c = normalized(emb[np.maximum(ids, 0)])
        c[ids < 0] = 0
        ci = c @ item_w + item_b
        v = views[owner]
        cos = np.einsum("ij,ikj->ik", c, v)
        parts = [
            src[rows, None],
            cos[:, 0, None],
            ci,
            4 * ci * (usr[owner] + hist[owner]) / 2,
            cos,
        ]
        for W, cent in zip(proj, pv):
            a = unit(c @ W)
            parts.append(np.einsum("ij,ikj->ik", a, cent[owner]))
        output[rows] = np.column_stack(parts)
        if b % 4800 == 0:
            print(split, b, len(n), round(monotonic() - t, 1), flush=True)
    if not np.isfinite(output).all():
        raise ValueError("Nonfinite frozen E125 features")
    path_tmp = path.with_suffix(".partial.npy")
    np.save(path_tmp, output)
    path_tmp.replace(path)
    receipt = dict(
        stage="frozen learned E125 input item and user projections plus 15 symmetric contrastive metric projections of the user and three history summaries",
        dimension=width,
        rows=len(src),
        checkpoint=str(SOURCE / "selected.pt"),
        seconds=monotonic() - t,
    )
    (OUT / f"{split}-tokens.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(split, receipt, flush=True)


def unit(x):
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True)).clip(0.000001)


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    for split in ("test", "val"):
        extract(split)
