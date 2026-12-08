"""Fit a conditional neural readout of two full production rankers on fixed randomized slates."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

from ...cross_seed_latents.measure import input_views, CACHE
from ..organic_choices.evaluate import baselines
from ..choice_expert.evaluate import (
    FIT_END,
    TUNE_END,
    components,
    calibration,
    official_scorer,
    ranked_metrics,
)
from ..choice_expert.release.second import WORK as CHOICE
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import HERE as COV, apply
from ..cross_category_audience.evaluate import combine
from .oracle import permuted_groups

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-graph-readout-r02")
CACHE_42 = Path("/tmp/avito-cross-seed-latents-039")
BATCH = 64
EPOCHS = 2
SEEDS = (42, 666)
ARMS = ("real", "shuffled", "one_group")
WEIGHTS = (0.0, 0.25, 0.5, 1.0)


def inputs():
    raw, permitted, anchor, models, _ = baselines()
    keys, old, new = arrays("val")
    assert keys.cast(raw.select("feed_id", "item_id").schema).equals(
        raw.select("feed_id", "item_id")
    )
    ordered, _, hidden = input_views(CACHE_42, CACHE)
    assert raw.select("feed_id", "item_id", "target").equals(
        ordered.select("feed_id", "item_id", "target")
    )
    take = ordered["offset"].to_numpy()
    # Row ordering from the raw records is different from the checkpoint cache.
    views = np.concatenate([h[take] for h in hidden], axis=1)
    assert np.isfinite(views).all()
    f, it, t, u, y = (
        raw[k].to_numpy()
        for k in ("feed_id", "item_id", "timestamp", "user_id", "target")
    )
    starts, sizes = components(f)
    official = t > FIT_END
    boundary = np.quantile(t[starts][permitted[starts]], 2 / 3)
    h = permitted & (t > boundary)
    excluded = np.unique(u[h & (u > 0)])
    tr = permitted & (t <= boundary) & ~np.isin(u, excluded)
    assert not np.intersect1d(u[tr & (u > 0)], u[h & (u > 0)]).size
    assert not np.intersect1d(u[permitted & (u > 0)], u[official & (u > 0)]).size
    cp = pl.read_parquet(CHOICE / "validation-predictions-equal-42-666.parquet")
    assert (
        cp.select("feed_id", "item_id", "target")
        .cast(raw.select("feed_id", "item_id", "target").schema)
        .equals(raw.select("feed_id", "item_id", "target"))
    )
    diff = cp["direct"].to_numpy().astype(float) - cp["intrinsic"].to_numpy().astype(
        float
    )
    base_inner, _ = calibration(anchor, diff, y, f, tr, starts, sizes)
    base_inner, _ = combine(base_inner, [old, new], y, tr, f)
    ref = json.loads((COV / "submission.json").read_text())
    base_all = apply(models["choice_release"], old, new, f, ref["calibration"])
    return dict(
        views=views,
        f=f,
        it=it,
        y=y,
        t=t,
        starts=starts,
        sizes=sizes,
        g=old.astype("i8") + 2 * new,
        inner=(tr[starts], h[starts], base_inner),
        final=(permitted[starts], official[starts], base_all),
    )


def scatter_total(x, group, groups):
    acc = torch.zeros((groups,) + x.shape[1:], dtype=x.dtype, device=x.device)
    return acc.index_add_(0, group, x)


def group_logsum(x, group, groups):
    m = torch.full((groups,), -torch.inf, dtype=x.dtype).scatter_reduce_(
        0, group, x.detach(), reduce="amax"
    )
    return (
        torch.where(m.isfinite(), m, 0.0)
        + scatter_total((x - m[group]).exp(), group, groups).clamp_min(1e-20).log()
    )


class ConditionalReadout(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(d + 1, 48), nn.LayerNorm(48), nn.GELU())
        self.compete = nn.Sequential(
            nn.Linear(48 * 2 + 6, 40), nn.GELU(), nn.Linear(40, 1)
        )
        self.within = nn.Sequential(
            nn.Linear(48 * 3 + 6, 40), nn.GELU(), nn.Linear(40, 1)
        )
        for m in (self.compete[-1], self.within[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x, b, flag, feed, nfeed):
        h = self.encode(torch.cat([x, b[:, None]], dim=1))
        g = feed * 4 + flag
        ng = nfeed * 4
        group_b = group_logsum(b, g, ng)
        feed_b = group_logsum(b, feed, nfeed)
        mix = scatter_total(h * (b - group_b[g]).exp()[:, None], g, ng)
        general = scatter_total(h * (b - feed_b[feed]).exp()[:, None], feed, nfeed)
        types = torch.eye(4).repeat(nfeed, 1)
        log_mass = (group_b - feed_b.repeat_interleave(4)).clamp(min=-12.0, max=0.0)
        size = torch.bincount(g, minlength=ng).float()
        group_x = torch.cat(
            [
                mix,
                general.repeat_interleave(4, dim=0),
                types,
                log_mass[:, None],
                size.log1p()[:, None],
            ],
            dim=1,
        )
        shift = self.compete(group_x).view(-1)
        item = self.within(torch.cat([h, group_x[g]], dim=1)).view(-1)
        normalizer = group_logsum(b + item, g, ng) - group_b
        # Changing the within-group score cannot alter this group's total mass by itself.
        return item - normalizer[g] + shift[g]


def batches(ids, st, n, shuffle=None):
    if shuffle is not None:
        ids = shuffle.permutation(ids)
    for j in range(0, len(ids), BATCH):
        k = ids[j : j + BATCH]
        rows = np.concatenate([np.arange(st[i], st[i] + n[i]) for i in k])
        yield k, rows, torch.from_numpy(np.repeat(np.arange(len(k)), n[k]))


def fit(x, b, g, y, st, n, train, evaluate, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ConditionalReadout(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.0006, weight_decay=0.02)
    ix = np.flatnonzero(train)
    disc = 1 / np.log2(np.arange(n.max() + 1) + 2)
    idcg = torch.tensor(np.r_[0.0, np.cumsum(disc)], dtype=torch.float32)
    for epoch in range(EPOCHS):
        model.train()
        for feeds, r, fi in batches(ix, st, n, rng):
            ng = len(feeds)
            delta = model(x[r], b[r], g[r], fi, ng)
            z = b[r] + delta
            ls = group_logsum(z, fi, ng)
            k = scatter_total(y[r], fi, ng)
            loss = ((k * ls - scatter_total(z * y[r], fi, ng)) / idcg[k.long()]).mean()
            mass = (b[r] - group_logsum(b[r], fi, ng)[fi]).exp()
            pen = scatter_total(delta.square() * mass, fi, ng).mean()
            opt.zero_grad(set_to_none=True)
            (loss + 0.12 * pen).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    test = np.flatnonzero(evaluate)
    out = np.zeros(len(b), "f4")
    model.eval()
    with torch.no_grad():
        for feed, r, fi in batches(test, st, n):
            out[r] = model(x[r], b[r], g[r], fi, len(feed)).numpy()
    return out, model


def count_metrics(pred, base, raw, which):
    f, it, y = (raw[k][which] for k in ("f", "it", "y"))
    s = pred[which].astype("f4")
    n, top = ranked_metrics(s, f, it, y)
    n0, t0 = ranked_metrics(base[which], f, it, y)
    off = official_scorer()(pl.DataFrame(dict(feed_id=f, target=y, score=s)))["ndcg"]
    np.testing.assert_allclose(off, n.mean(), atol=1e-12, rtol=0)
    return dict(
        feeds=len(n),
        ndcg=float(off),
        base=float(n0.mean()),
        delta=float((n - n0).mean()),
        first_fixed=int(((y[top] > 0) & (y[t0] == 0)).sum()),
        first_lost=int(((y[top] == 0) & (y[t0] > 0)).sum()),
    )


def main():
    torch.set_num_threads(2)
    WORK.mkdir(exist_ok=True)
    a = inputs()
    st, n = a["starts"], a["sizes"]
    out = {"epochs": EPOCHS, "seeds": SEEDS, "weights": WEIGHTS, "splits": {}}
    choices = {}
    for stage in ("inner", "final"):
        train, evaluate, base = a[stage]
        train_rows = np.repeat(train, n)
        center = a["views"][train_rows].mean(axis=0, dtype="f8").astype("f4")
        scale = a["views"][train_rows].std(axis=0, dtype="f8").clip(0.05).astype("f4")
        x = (a["views"] - center) / scale
        np.clip(x, -8.0, 8.0, out=x)
        x, b, y = map(torch.from_numpy, (x, base.astype("f4"), a["y"].astype("f4")))
        groups = dict(
            real=a["g"],
            shuffled=permuted_groups(a["g"], base, a["f"], a["it"], st, n),
            one_group=np.zeros(len(base), "i8"),
        )
        test = np.repeat(evaluate, n)
        waves = (
            {"inner": test}
            if stage == "inner"
            else {
                "early": test & (a["t"] <= TUNE_END),
                "late": test & (a["t"] > TUNE_END),
            }
        )
        current = dict(
            train=int(train.sum()),
            valid=int(evaluate.sum()),
            arms={},
            shuffled_fraction=float(
                (groups["shuffled"] != groups["real"])[test].mean()
            ),
        )
        out["splits"][stage] = current
        for arm in ARMS:
            g = torch.from_numpy(groups[arm])
            all_preds = []
            for seed in SEEDS:
                preds, model = fit(x, b, g, y, st, n, train, evaluate, seed)
                all_preds.append(preds)
                if stage == "final":
                    torch.save(
                        dict(model=model.state_dict(), center=center, scale=scale),
                        WORK / f"{arm}-{seed}.pt",
                    )
            mean = np.mean(all_preds, axis=0)
            if stage == "inner":
                values = {
                    w: count_metrics(base + w * mean, base, a, test) for w in WEIGHTS
                }
                choices[arm] = max(WEIGHTS, key=lambda w: values[w]["ndcg"])
                current["arms"][arm] = dict(selected=choices[arm], scores=values)
            else:
                current["arms"][arm] = {
                    wave: {
                        tag: count_metrics(base + w * mean, base, a, mask)
                        for tag, w in [
                            ("chosen", choices[arm]),
                            ("fixed_half", 0.5),
                            ("full", 1.0),
                        ]
                    }
                    for wave, mask in waves.items()
                }
                np.save(WORK / f"{arm}-delta.npy", mean)
            (HERE / "results.json").write_text(
                json.dumps(out, indent=2, allow_nan=False) + "\n"
            )
            print(stage, arm, current["arms"][arm], flush=True)
        del x
    ref = json.loads((COV / "submission.json").read_text())
    for wave, metrics in current["arms"]["real"].items():
        np.testing.assert_allclose(
            metrics["chosen"]["base"],
            ref["waves"][wave]["choice_release"]["all"]["ndcg"],
            atol=1e-12,
        )
    print("official base verified", flush=True)


if __name__ == "__main__":
    main()
