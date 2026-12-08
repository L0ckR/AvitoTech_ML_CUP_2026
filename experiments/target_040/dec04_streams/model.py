"""Fit monotone conditional mixture experts to past production orders, with source-only click calibration."""

import argparse
import json

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F
from experiments.target_040.dec04_exposure.matrix import OUT as EXP
from experiments.target_040.dec04_signal.competition import FLAT
from experiments.target_040.dec04_transition.transition import HOST

OUT = HOST / "dec04_streams"
EXPERTS = {
    "user_tower": ("cos_user", "user_dot_raw", "ctx_nd_ucent", "ctx_nd_knn_u"),
    "recent_seed": (
        "newest_cos",
        "recent4_peak",
        "recent16_logmeanexp",
        "ctx_hn_margin",
    ),
    "history_interest": ("all_peak", "closest_in_category", "type2_peak", "type3_peak"),
    "category_market": ("f1", "f2", "f3", "market_share"),
    "slate_neighbors": ("ctx_nd_top5h", "ctx_nd_top5u", "centrality", "ctx_nd_max"),
    "fresh_or_engaged": (
        "freshness",
        "f5",
        "history_category_8",
        "history_category_32",
    ),
}
K = len(EXPERTS)
D = 4
FEATURE_NAMES = [
    "log_mixture",
    "log_single",
    "mixture_vs_single",
    "responsibility_entropy",
    *[f"posterior_{k}" for k in EXPERTS],
    *[f"local_rank_{k}" for k in EXPERTS],
    *[f"component_log_density_{k}" for k in EXPERTS],
    "source_click_score",
]


def frame_data(split):
    meta = dict(np.load(EXP / split / "roster.npz"))
    f = pl.read_parquet(FLAT / split / "feeds.parquet")[meta["ids"]]
    return f, meta


def prep(split):
    OUT.mkdir(exist_ok=True, parents=True)
    f, meta = frame_data(split)
    starts = meta["starts"]
    n = np.diff(starts)
    src = np.load(EXP / split / "x.npy", mmap_mode="r")
    nm = json.loads((EXP / split / "info.json").read_text())["features"]
    if split == "train":
        keep = meta["uniform"]
    else:
        keep = np.ones(len(f), bool)
    ids = np.flatnonzero(keep)
    nn = n[ids]
    total = int(nn.sum())
    xx = np.lib.format.open_memmap(
        OUT / f"{split}-x.temp.npy", mode="w+", dtype="f2", shape=(total, K, D, 2)
    )
    qq = np.zeros((len(ids), 11), "f4")
    at = 0
    for p in range(0, len(ids), 160):
        pick = ids[p : p + 160]
        ns = n[pick]
        oo = ns.cumsum() - ns
        ff = np.repeat(np.arange(len(ns)), ns)
        rows = starts[pick][ff] + np.arange(ns.sum()) - oo[ff]
        data = src[rows].astype("f4")
        f2 = data[:, nm.index("f2")]
        # A nonzero f2 equality group is a pre-display market cue available to every source arm.
        raw = (
            pl.DataFrame({"g": ff, "f2": f2})
            .select(pl.len().over("g", "f2"))[:, 0]
            .to_numpy()
            / ns[ff]
        )
        mshare = np.where((f2 > 0.025) & (f2 < 0.97), raw, 0)
        cols = []
        for names in EXPERTS.values():
            for col in names:
                if col == "market_share":
                    cols.append(mshare)
                elif col == "freshness":
                    cols.append(-data[:, nm.index("f4")])
                else:
                    cols.append(data[:, nm.index(col)])
        z = np.column_stack(cols).astype("f4")
        z = np.nan_to_num(z, nan=0, posinf=0, neginf=0)
        mean = (np.add.reduceat(z, oo, axis=0) / ns[:, None]).astype("f4")
        centered = z - mean[ff]
        sd = np.sqrt(np.add.reduceat(centered**2, oo, axis=0) / ns[:, None]).astype(
            "f4"
        )
        norm = np.clip(centered / np.maximum(sd[ff], 0.025), -4, 4).reshape(-1, K, D)
        xx[at : at + len(z), :, :, 0] = norm
        xx[at : at + len(z), :, :, 1] = np.maximum(norm, 0)
        fs = f[pick]
        qq[p : p + len(pick)] = np.column_stack(
            [
                np.ones(len(ns)),
                np.log1p(ns) / 5.0,
                np.log1p(fs["H"].to_numpy()) / 5.0,
                fs["user_id"].to_numpy() == 0,
                np.add.reduceat(data[:, nm.index("candidate_missing")], oo) / ns,
                mean[:, 0],
                mean[:, 4],
                mean[:, 8],
                sd[:, 12],
                np.add.reduceat(mshare, oo) / ns,
                mean[:, 16],
            ]
        )
        at += len(z)
    xx.flush()
    del xx
    (OUT / f"{split}-x.temp.npy").replace(OUT / f"{split}-x.npy")
    if split == "train":
        gr = np.repeat(keep, n)
        label = meta["labels"][gr]
        pos = meta["positions"][gr]
    else:
        label = pos = np.empty(0, "i1")
    np.savez(
        OUT / f"{split}-layout.npz",
        fidx=meta["ids"][ids],
        q=qq,
        n=nn,
        label=label,
        pos=pos,
    )
    print(split, "source panel prepared", len(ids), total, flush=True)


class Experts(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.theta = nn.Parameter(torch.full((K, D, 2), -2.0))
        self.simple = nn.Parameter(torch.full((K, D, 2), -3.5))
        self.gate = nn.Linear(width, K, bias=False)
        nn.init.zeros_(self.gate.weight)

    def forward(self, x, q, g, n):
        def logp(score):
            shape = (len(n), score.shape[1])
            gi = g[:, None].expand_as(score)
            maximum = (
                torch.full(shape, -1.0e9)
                .scatter_reduce(0, gi, score, "amax", include_self=True)
                .detach()
            )
            v = score - maximum[g]
            den = torch.zeros(shape).scatter_add_(0, gi, v.exp())
            return v - den[g].clamp_min(1.0e-12).log()

        mono = F.softplus(self.theta)
        logits = (x * mono).sum((2, 3))
        component = logp(logits)
        loggate = F.log_softmax(self.gate(q), dim=1)
        joint = component + loggate[g]
        mixture = torch.logsumexp(joint, dim=1)
        single = logp((x * F.softplus(self.simple)).sum((1, 2, 3))[:, None])[:, 0]
        return mixture, single, torch.exp(joint - mixture[:, None]), component, loggate


class Panel:
    def __init__(self, split):
        j = dict(np.load(OUT / f"{split}-layout.npz"))
        self.metadata = pl.read_parquet(FLAT / split / "feeds.parquet")[j["fidx"]]
        self.x = np.load(OUT / f"{split}-x.npy", mmap_mode="r")
        self.q, self.n, self.y, self.pos = [j[k] for k in ("q", "n", "label", "pos")]
        self.off = self.n.cumsum() - self.n

    def batch(self, pick):
        n = self.n[pick]
        g = np.repeat(np.arange(len(pick)), n)
        off = n.cumsum() - n
        rows = self.off[pick][g] + np.arange(n.sum()) - off[g]
        x = torch.from_numpy(self.x[rows].astype("f4"))
        return (
            rows,
            x,
            torch.from_numpy(self.q[pick]),
            torch.from_numpy(g),
            torch.from_numpy(n),
        )


def observed(p, n, g):
    # A normalized production prefix supplies weak supervision; positions never enter the candidate inputs.
    v = np.exp(-p / (2.0 + 0.14 * n[g]))
    st = n.cumsum() - n
    return (v / np.add.reduceat(v, st)[g]).astype("f4")


def loss_for(model, data, pick):
    r, x, q, g, n = data.batch(pick)
    mix, single, *_ = model(x, q, g, n)
    t = torch.from_numpy(observed(data.pos[r], n.numpy(), g.numpy()))
    l = -(mix * t).sum() / len(n)
    b = -(single * t).sum() / len(n)
    return l, b


def features(model, data, rows):
    values = np.empty((int(data.n[rows].sum()), len(FEATURE_NAMES) - 1), "f4")
    i = 0
    model.eval()
    with torch.inference_mode():
        for p in range(0, len(rows), 160):
            r, x, q, g, n = data.batch(rows[p : p + 160])
            mix, base, resp, comp, _ = model(x, q, g, n)
            gg = g.numpy()
            ns = n.numpy()
            off = ns.cumsum() - ns
            m = ns[gg]
            rr = resp.numpy()
            cmp = comp.numpy()
            # Fractional rank of each component score among its soft membership within the same slate.
            local = np.zeros_like(rr)
            for k in range(K):
                order = np.lexsort((cmp[:, k], gg))
                mass = rr[order, k].astype("f8")
                component_score = cmp[order, k]
                # All tied scores receive the midpoint of their full combined membership mass.
                new = np.r_[True, (np.diff(gg) != 0) | (np.diff(component_score) != 0)]
                block = np.flatnonzero(new)
                block_mass = np.add.reduceat(mass, block)
                midpoint = np.cumsum(block_mass) - 0.5 * block_mass
                total = np.add.reduceat(mass, off)
                before = np.r_[0.0, np.cumsum(total[:-1])]
                local[order, k] = (
                    midpoint[np.cumsum(new) - 1] - before[gg]
                ) / np.maximum(total[gg], 1.0e-5)
            v = np.column_stack(
                [
                    mix.numpy() + np.log(m),
                    base.numpy() + np.log(m),
                    (mix - base).numpy(),
                    -(rr * np.log(np.maximum(rr, 1.0e-8))).sum(1),
                    rr,
                    local * rr,
                    (cmp + np.log(m)[:, None]) * rr,
                ]
            )
            values[i : i + len(v)] = v
            i += len(v)
    return values


def fitted():
    d = Panel("train")
    t = d.metadata["timestamp"].to_numpy()
    cuts = np.quantile(t, [0.70, 0.85], method="lower")
    winner = t <= cuts[0]
    cal = (t > cuts[0]) & (t <= cuts[1])
    hold = t > cuts[1]
    u = d.metadata["user_id"].to_numpy()
    winner &= ~np.isin(u, np.unique(u[(cal | hold) & (u > 0)]))
    cal &= ~np.isin(u, np.unique(u[hold & (u > 0)]))
    train = np.flatnonzero(winner)
    rng = np.random.default_rng(20261205)
    torch.manual_seed(20261205)
    torch.set_num_threads(1)
    model = Experts(d.q.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=0.025)
    # Seven full passes are fixed before opening the chronological source holdout or official val.
    for epoch in range(7):
        model.train()
        order = rng.permutation(train)
        if epoch == 4:
            for pg in opt.param_groups:
                pg["lr"] *= 0.5
        for p in range(0, len(order), 96):
            ids = order[p : p + 96]
            l, b = loss_for(model, d, ids)
            obj = (
                l
                + b
                + 0.0004 * (model.gate.weight**2).sum()
                + 0.0003 * (F.softplus(model.theta) ** 2).sum()
            )
            opt.zero_grad(set_to_none=True)
            obj.backward()
            opt.step()
        print("source epoch", epoch + 1, flush=True)
    sf = np.flatnonzero(hold)
    v = np.zeros(2)
    model.eval()
    with torch.inference_mode():
        for p in range(0, len(sf), 128):
            ids = sf[p : p + 128]
            a, b = loss_for(model, d, ids)
            v += len(ids) * np.array([a.item(), b.item()])
    v /= len(sf)
    c = np.flatnonzero(cal)
    x = features(model, d, c)
    mask = np.repeat(cal, d.n)
    el = d.y[mask]
    pos = d.pos[mask]
    ns = d.n[cal]
    offs = ns.cumsum() - ns
    # Matched within-feed negatives reduce production position bias when calibrating click affinity.
    X = []
    mass = []
    for o, nn in zip(offs, ns, strict=True):
        rs = np.arange(o, o + nn)
        pp = rs[el[rs] > 0]
        ng = rs[el[rs] == 0]
        if not len(pp) or not len(ng):
            continue
        for r in pp:
            delta = np.abs(np.log1p(pos[ng]) - np.log1p(pos[r]))
            local = ng[np.argpartition(delta, min(11, len(ng) - 1))[:12]]
            neg = rng.choice(local, size=3)
            X.extend(x[r] - x[neg])
            mass.extend([1.0 / (3 * len(pp))] * 3)
    X = np.asarray(X, "f4")
    w = np.asarray(mass, "f4")
    # One regularized pairwise logistic update, fitted on source clicks subsequent to decomposition.
    gram = X.T @ (w[:, None] * X)
    grad = X.T @ w
    coef = np.linalg.solve(
        gram + 0.25 * np.diag(np.maximum(np.diag(gram), 1.0)), 2 * grad
    ).astype("f4")
    torch.save(model.state_dict(), OUT / "experts.pt")
    np.save(OUT / "source-click.npy", coef)
    info = dict(
        uniform_train_feeds=len(d.n),
        source_order_fit=len(train),
        source_click_calibration=len(c),
        source_future_hold=len(sf),
        source_future_nll_mixture=v[0],
        source_future_nll_single=v[1],
        source_future_nll_uniform=float(np.log(d.n[sf]).mean()),
        train_order_cut=int(cuts[0]),
        train_click_cut=int(cuts[1]),
        click_pairs=len(w),
        experts=EXPERTS,
        features=FEATURE_NAMES,
        positive_weights=F.softplus(model.theta).detach().numpy().tolist(),
        base_source=str(EXP / "train/info.json"),
    )
    (OUT / "training.json").write_text(json.dumps(info, indent=2) + "\n")
    print(
        info["source_future_nll_mixture"], info["source_future_nll_single"], flush=True
    )


def infer(split):
    d = Panel(split)
    model = Experts(d.q.shape[1])
    torch.set_num_threads(1)
    model.load_state_dict(
        torch.load(OUT / "experts.pt", map_location="cpu", weights_only=True)
    )
    x = features(model, d, np.arange(len(d.n)))
    w = np.load(OUT / "source-click.npy")
    xx = np.column_stack([x, x @ w]).astype("f4")
    assert np.isfinite(xx).all()
    np.save(OUT / f"{split}-features.npy", xx)
    print(split, xx.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", nargs="+", choices=["prepare", "fit", "val", "test"])
    for s in p.parse_args().stage:
        if s == "prepare":
            for split in ("train", "val", "test"):
                prep(split)
        elif s == "fit":
            fitted()
        else:
            infer(s)
