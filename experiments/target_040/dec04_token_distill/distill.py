"""Distill two external test rankings into frozen FDX hidden states and historical transition features."""

import argparse
import json

import numpy as np
import polars as pl
import torch
from torch import nn

from experiments.target_040.dec04_ensemble.mixer import layout, transformed
from experiments.target_040.dec04_stack.distill import donor_scores
from experiments.target_040.dec04_readout.ridge import CACHE, FLAT, digest, zscore
from experiments.target_040.dec04_transition.transition import HOST, OUT as TRANS

OUT = HOST / "dec04_token_distill"
TOK = HOST / "dec04_readout"
PROXY = CACHE / "dec04_stack"
D = 116
EXTRA = 16


def anchors(split, n):
    _, idx, _, g = layout(split)
    raw = np.load(CACHE / "fdx-pilot-all" / f"fdx-{split}.npy")
    old = np.load(PROXY / f"proxy-{split}.npy")
    base = transformed(raw, idx, n, g)[1]
    return np.column_stack([base, base, old, old]).astype("f4")


def prep(split):
    OUT.mkdir(exist_ok=True, parents=True)
    f, off, n, g = layout(split)
    if split == "test":
        keys = np.column_stack(
            [f["feed_id"].to_numpy()[g], np.load(FLAT / "test/cand_item_id.npy")]
        )
        donor = donor_scores({"keys": keys, "tab": f, "rowfeed": g})
        assert donor.shape == (2904806, 2)
        np.save(OUT / "donors.npy", donor)
        del donor, keys
    raw = np.load(TOK / f"fdx-{split}.npy", mmap_mode="r")
    source_logits = np.load(CACHE / "fdx-pilot-all" / f"fdx-{split}.npy", mmap_mode="r")
    tf = [
        np.load(o / f"{split}-features.npy", mmap_mode="r")
        for o in (TRANS, TRANS / "category")
    ]
    dense = [
        np.load(FLAT / split / f"cand_f{i}.npy", mmap_mode="r") for i in range(1, 6)
    ]
    aa = anchors(split, n)
    np.save(OUT / f"{split}-anchors.npy", aa)
    # Within-slate centering guards against buyer-specific offsets. Uncentred coordinates preserve query context.
    W = 2 * D + 2 * EXTRA + 5 + 3
    x = np.lib.format.open_memmap(
        OUT / f"{split}-features.temp.npy", mode="w+", dtype="f2", shape=(len(g), W)
    )
    for k in range(0, len(n), 256):
        ns = n[k : k + 256]
        s = slice(off[k], off[k] + ns.sum())
        z = raw[s].astype("f4")
        z[:, 58:] -= z[:, :58]
        h = np.column_stack([z, tf[0][s], tf[1][s]])
        gg = np.repeat(np.arange(len(ns)), ns)
        o = ns.cumsum() - ns
        mu = (np.add.reduceat(h.astype("f8"), o, axis=0) / ns[:, None]).astype("f4")
        residual = h - mu[gg]
        sd = np.sqrt(np.add.reduceat(residual**2, o, axis=0) / ns[:, None])
        local = np.clip(residual / np.maximum(sd[gg], 0.02), -5, 5)
        feats = np.column_stack(
            [
                h,
                local,
                *[np.nan_to_num(v[s], nan=0.0, posinf=0.0, neginf=0.0) for v in dense],
                aa[s, 0],
                zscore(source_logits[s], ns),
                np.log1p(ns[gg]),
            ]
        )
        x[s] = np.clip(feats, -10000, 10000).astype("f2")
    x.flush()
    del x
    (OUT / f"{split}-features.temp.npy").replace(OUT / f"{split}-features.npy")
    print("prepared", split, len(n), len(g), W, flush=True)


def roster():
    test, _, _, _ = layout("test")
    val, _, _, _ = layout("val")
    u = test["user_id"].to_numpy()
    fi = test["feed_id"].to_numpy()
    vu = val["user_id"].to_numpy()
    group = np.where(u > 0, u, -1 - fi.astype("i8"))
    bucket = pl.Series(group).hash(3077).to_numpy() % 5
    held = bucket == 0  # Old surrogate also held these exact buyers.
    before = (~held) & ~np.isin(u, vu[vu > 0])
    dev = before & (pl.Series(group).hash(260411).to_numpy() % 9 == 0)
    train = before & ~dev
    assert not np.intersect1d(group[held], group[train | dev]).size
    assert not np.intersect1d(group[dev], group[train]).size
    expected = json.loads((PROXY / "distill.json").read_text())
    assert held.sum() == expected["withheld_test_teacher_feeds"] == 5730
    assert before.sum() == expected["train_test_teacher_feeds"] == 22791
    np.savez(
        OUT / "test-buyer-partition.npz", train=train, dev=dev, held=held, feed_id=fi
    )
    print(
        "locked teacher buyer roster",
        train.sum(),
        dev.sum(),
        held.sum(),
        pl.__version__,
        flush=True,
    )


class Model(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.cat = nn.Embedding(54, 12)
        self.body = nn.Sequential(
            nn.Linear(width + 12, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Linear(160, 96),
            nn.SiLU(),
            nn.Linear(96, 4),
        )

    def forward(self, x, c):
        return self.body(torch.cat((x, self.cat(c)), 1))


def rank_stats(score, target, n):
    ix = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    from experiments.target_040.fdx_pilot.blend import midrank

    ranks = [np.asarray(midrank(v, group), dtype="f8") for v in (score, target)]
    rz = []
    for r in ranks:
        m = np.add.reduceat(r, ix) / n
        rc = r - m[group]
        sd = np.sqrt(np.add.reduceat(rc**2, ix) / n)
        rz.append(rc / np.maximum(sd[group], 1e-8))
    corr = np.add.reduceat(rz[0] * rz[1], ix) / n
    top = [np.maximum.reduceat(v, ix)[group] == v for v in (score, target)]
    # Credit the top item only when its index is a teacher maximizer; deterministic tie order.
    choice = np.minimum.reduceat(
        np.where(top[0], np.arange(len(score)), len(score)), ix
    )
    return dict(
        spearman=float(corr.mean()),
        top1=float(top[1][choice].mean()),
        rmse=float(np.sqrt(np.mean((score - target) ** 2))),
    )


class Split:
    def __init__(self, name):
        self.x = np.load(OUT / f"{name}-features.npy", mmap_mode="r")
        self.cat = np.load(FLAT / name / "cand_category_id.npy")
        self.anchors = np.load(OUT / f"{name}-anchors.npy")
        self.frame, self.off, self.n, self.g = layout(name)

    def inputs(self, r, mean, sd):
        x = np.clip((self.x[r].astype("f4") - mean) / sd, -6, 6)
        return torch.from_numpy(x), torch.from_numpy(self.cat[r].astype("i8"))


def inference(data, model, mean, sd, idx=None):
    if idx is None:
        idx = np.arange(len(data.cat))
    result = np.empty((len(idx), 4), "f4")
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(idx), 8192):
            s = slice(i, i + 8192)
            result[s] = (
                model(*data.inputs(idx[s], mean, sd)).numpy() + data.anchors[idx[s]]
            )
    return result


def summaries(pred, donor, old, fdx, n):
    res = {}
    middle = donor.mean(1)
    for name, p in [
        ("fdx", fdx),
        ("old_proxy", old),
        ("independent", pred[:, :2].mean(1)),
        ("proxy_corrected", pred[:, 2:].mean(1)),
    ]:
        res[name] = dict(consensus=rank_stats(p, middle, n))
        for j, teacher in enumerate(("E155", "E125b")):
            target = (
                p
                if name in ("fdx", "old_proxy")
                else pred[:, (0 if name == "independent" else 2) + j]
            )
            res[name][teacher] = rank_stats(target, donor[:, j], n)
    return res


def train():
    torch.set_num_threads(2)
    torch.manual_seed(20261204)
    rng = np.random.default_rng(20261204)
    d = Split("test")
    v = Split("val")
    with np.load(OUT / "test-buyer-partition.npz") as sp:
        fit, dev, held = [sp[key] for key in ("train", "dev", "held")]
        np.testing.assert_array_equal(sp["feed_id"], d.frame["feed_id"].to_numpy())
    assert held.sum() == 5730 and (fit | dev).sum() == 22791
    donor = np.load(OUT / "donors.npy")
    target = np.column_stack([donor, donor]).astype("f4")
    residual = target - d.anchors
    frows = np.flatnonzero(fit[d.g])
    sample = rng.choice(frows, size=min(200000, len(frows)), replace=False)
    mean = d.x[sample].mean(0, dtype="f8").astype("f4")
    sd = np.maximum(d.x[sample].std(0, dtype="f8"), 1.0e-3).astype("f4")
    de = np.flatnonzero(dev[d.g])
    dm = donor[de]
    wt = (1.0 + 1.2 * (donor.mean(1) > 1.0) + 0.5 * (donor.mean(1) > 1.7)) / np.sqrt(
        np.maximum(d.n[d.g] / 96.0, 0.25)
    )
    wt = wt.astype("f4")
    model = Model(len(mean))
    opt = torch.optim.AdamW(model.parameters(), lr=0.00085, weight_decay=0.004)
    history = []
    best = np.inf
    best_state = None
    for ep in range(1, 9):
        model.train()
        if ep in (5, 7):
            for pg in opt.param_groups:
                pg["lr"] *= 0.5
        for rows in np.array_split(
            rng.permutation(frows), int(np.ceil(len(frows) / 4096))
        ):
            out = model(*d.inputs(rows, mean, sd))
            error = torch.square(out - torch.from_numpy(residual[rows]))
            loss = (error * torch.from_numpy(wt[rows, None])).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        pred = inference(d, model, mean, sd, de)
        result = summaries(pred, dm, d.anchors[de, 2], d.anchors[de, 0], d.n[dev])
        err = (
            sum(
                result[arm]["consensus"]["rmse"]
                for arm in ("independent", "proxy_corrected")
            )
            / 2
        )
        history.append(dict(epoch=ep, dev=result))
        if err < best:
            best = err
            best_state = {k: x.detach().clone() for k, x in model.state_dict().items()}
            best_epoch = ep
        print(
            "epoch",
            ep,
            "dev objective",
            err,
            "top",
            result["proxy_corrected"]["consensus"]["top1"],
            flush=True,
        )
    model.load_state_dict(best_state)
    torch.save(
        dict(
            state=best_state,
            epoch=best_epoch,
            means=torch.from_numpy(mean),
            stds=torch.from_numpy(sd),
        ),
        OUT / "model.pt",
    )
    pt = inference(d, model, mean, sd)
    pv = inference(v, model, mean, sd)
    for s, pred in [("val", pv), ("test", pt)]:
        path = OUT / f"heads-{s}.npy"
        np.save(path, pred)
        for label, sl in [
            ("independent", slice(0, 2)),
            ("proxy-corrected", slice(2, 4)),
        ]:
            np.save(OUT / f"{label}-{s}.npy", pred[:, sl].mean(1))
    heldr = np.flatnonzero(held[d.g])
    hold = summaries(
        pt[heldr], donor[heldr], d.anchors[heldr, 2], d.anchors[heldr, 0], d.n[held]
    )
    r = dict(
        fit_test_feeds=int(fit.sum()),
        dev_test_feeds=int(dev.sum()),
        held_test_feeds=int(held.sum()),
        external_donors="E155,E125b from supplied parquet aligned to (feed_id,item_id); transformed to within-feed normal quantiles",
        click_labels_used=0,
        best_epoch=best_epoch,
        epochs=history,
        held=hold,
        donor_sha256=digest(OUT / "donors.npy"),
        checkpoint_sha256=digest(OUT / "model.pt"),
        test_buyer_partition_sha256=digest(OUT / "test-buyer-partition.npz"),
        source_full_FDX_checkpoint=digest(CACHE / "fdx-pilot-all/fdx.pt"),
        directed_transition_training=json.loads((TRANS / "training.json").read_text())[
            "roster_sha256"
        ],
    )
    (OUT / "holdout.json").write_text(json.dumps(r, indent=2) + "\n")
    print("hold", json.dumps(hold), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stages", nargs="+", choices=["test", "val", "train", "roster"])
    for s in p.parse_args().stages:
        if s == "roster":
            roster()
        elif s == "train":
            train()
        else:
            prep(s)
