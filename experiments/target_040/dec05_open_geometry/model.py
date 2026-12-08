"""Learn a source-only low-rank map from past buying intent to item embeddings."""

import hashlib
import json

import numpy as np
import torch
from avito_ranker.data.flatten import read_flat, read_item_embeddings
from avito_ranker.metrics import ndcg_per_feed

from .data import OUT, SEED, arrays, contexts, unit

NAMES = ("cosine", "click", "shuffled", "open")
STEPS = 600
HALF = 96
RANK = 24


def fit():
    with np.load(OUT / "train.npz") as data:
        q = torch.tensor(data["query"].astype("f4"))
        choices = torch.tensor(unit(data["choices"]))
        shuffled = torch.tensor(unit(data["perm_positive"]))
        kind = data["kind"]
        part = data["partition"]
        buyers = data["buyer"]
        feeds = data["source"]
        witness = data["witness"]
    assert not np.intersect1d(buyers[part == 0], buyers[part == 1]).size
    src = arrays("train")
    assert (
        src["timestamp"][witness[part == 0]].max()
        < src["timestamp"][feeds[part == 1]].min()
    )
    rng = np.random.default_rng(SEED)
    click = np.flatnonzero(~kind & (part == 0))
    opened = np.flatnonzero(kind & (part == 0))
    # The first member of each batch and all the real/shuffled augmented menus match exactly.
    a = rng.choice(click, (STEPS, HALF))
    d = rng.choice(click, (STEPS, HALF))
    b = rng.choice(opened, (STEPS, HALF))
    torch.manual_seed(SEED)
    left0 = torch.randn(256, RANK) * 0.09
    right0 = torch.zeros(128, RANK)
    store = {}
    checks = {}
    for name in NAMES:
        left = torch.nn.Parameter(left0.clone())
        right = torch.nn.Parameter(right0.clone())
        opt = torch.optim.AdamW([left, right], lr=0.002, weight_decay=0.01)
        if name != "cosine":
            for i in range(STEPS):
                rows = np.r_[a[i], d[i] if name == "click" else b[i]]
                x = q[rows]
                c = choices[rows]
                if name == "shuffled":
                    c[HALF:, 0] = shuffled[rows[HALF:]]
                base = 0.5 * (x[:, :128] + x[:, 128:])
                delta = (x @ left) @ right.T
                raw = 8.0 * torch.einsum("bd,bkd->bk", base + delta, c)
                penalty = (
                    0.02 * (8.0 * torch.einsum("bd,bkd->bk", delta, c)).square().mean()
                )
                loss = (
                    torch.nn.functional.cross_entropy(
                        raw, torch.zeros(len(x), dtype=torch.long)
                    )
                    + penalty
                )
                opt.param_groups[0]["lr"] = (
                    0.002
                    * min(1.0, (i + 1) / 25)
                    * (0.15 + 0.85 * (1 + np.cos(i * np.pi / STEPS)) / 2)
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([left, right], 2.0)
                opt.step()
                if (i + 1) % 200 == 0:
                    print(name, i + 1, loss.item(), flush=True)
        store[name + "L"] = left.detach().numpy()
        store[name + "R"] = right.detach().numpy()
        checks[name] = float(torch.linalg.vector_norm(left.detach() @ right.detach().T))
    traininfo = {
        "optimizer_steps": STEPS,
        "paired_primary_rows_sha256": hashlib.sha256(
            a.astype("<i8").tobytes()
        ).hexdigest(),
        "paired_augmented_rows_sha256": hashlib.sha256(
            b.astype("<i8").tobytes()
        ).hexdigest(),
        "train_clicks": len(click),
        "train_confirmed_opens": len(opened),
        "train_buyers": len(np.unique(buyers[part == 0])),
        "later_held_buyers": len(np.unique(buyers[part == 1])),
        "max_training_witness_time": int(src["timestamp"][witness[part == 0]].max()),
        "min_held_offer_time": int(src["timestamp"][feeds[part == 1]].min()),
        "rank": RANK,
        "frobenius_delta": checks,
        "half_batch": HALF,
    }
    np.savez(OUT / "maps.npz", **store)
    np.save(OUT / "held-feeds.npy", np.unique(feeds[part == 1]))
    (OUT / "fit.json").write_text(json.dumps(traininfo, indent=2) + "\n")
    print(traininfo, flush=True)


def predict(split, ids=None, *, emit=True):
    data = arrays(split)
    bank = read_item_embeddings(split)
    params = np.load(OUT / "maps.npz")
    if ids is None:
        ids = np.arange(len(data["M"]))
    sizes = data["M"][ids].astype("i8")
    offs = sizes.cumsum() - sizes
    pred = np.empty((int(sizes.sum()), len(NAMES)), "f4")
    co = data["cand_off"]
    missing = 0
    for lo in range(0, len(ids), 128):
        fs = ids[lo : lo + 128]
        ns = sizes[lo : lo + 128]
        starts = ns.cumsum() - ns
        rr = np.arange(ns.sum()) + np.repeat(co[fs] - starts, ns)
        cat = data["cand_category_id"][rr]
        ix = data["cand_emb_idx"][rr]
        is_missing = ix < 0
        missing += int(is_missing.sum())
        c = unit(bank[np.maximum(ix, 0)])
        c[is_missing] = 0
        block = []
        g = []
        k = 0
        for f, start, n in zip(fs, starts, ns, strict=True):
            cats, inv = np.unique(cat[start : start + n], return_inverse=True)
            block.append(contexts(data, bank, int(f), cats))
            g.append(inv + k)
            k += len(cats)
        q = np.concatenate(block)
        joint = np.concatenate(g)
        base = 0.5 * (q[:, :128] + q[:, 128:])
        v = pred[offs[lo] : offs[lo] + len(rr)]
        for j, key in enumerate(NAMES):
            learned = (q @ params[key + "L"]) @ params[key + "R"].T
            v[:, j] = 8.0 * np.einsum("ij,ij->i", c, (base + learned)[joint])
    assert np.isfinite(pred).all()
    print(split, len(ids), len(pred), "no item vector", missing, flush=True)
    if not emit:
        return pred
    if split == "train":
        y = read_flat(split, "cand_target")
        rr = np.arange(sizes.sum()) + np.repeat(co[ids] - offs, sizes)
        target = y[rr]
        scores = {
            key: ndcg_per_feed(pred[:, j], target, offs, sizes)
            for j, key in enumerate(NAMES)
        }
        from ..fdx_pilot.blend import pair

        grp = data["user_id"][ids]
        report = {k: float(v.mean()) for k, v in scores.items()}
        report["paired_open_minus_click"] = pair(
            scores["open"], scores["click"], grp, ids
        )
        report["paired_open_minus_shuffled"] = pair(
            scores["open"], scores["shuffled"], grp, ids
        )
        report["full_slates"] = len(ids)
        report["rows"] = len(rr)
        (OUT / "held-source.json").write_text(json.dumps(report, indent=2) + "\n")
    else:
        np.save(OUT / f"{split}.npy", pred)
    return pred


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_available()
    fit()
    predict("train", np.load(OUT / "held-feeds.npy"))
    predict("val")
    from .report import evaluate

    evaluate()


if __name__ == "__main__":
    main()
