"""Train matched set retrieval with exact-category distractors, then supervised action choice."""

from .model import torch, SetRanker, F
import argparse
import json
import time
import math
import numpy as np
import polars as pl
from .data import HERE, WORK, CUT, NX, NH, NM, NQ

SEED = 20261120
ARMS = ["real", "sham", "direct"]


def source():
    ro = pl.read_parquet(WORK / "source.parquet")
    return ro, {
        k: np.load(WORK / ("source-" + k + ".npy"), mmap_mode="r")
        for k in ["v", "cat", "u", "aux", "idx"]
    }


def batch(D, ix):
    return {k: torch.from_numpy(np.asarray(v[ix])).to("cuda") for k, v in D.items()}


def rival(group, cacheid, gen):
    """Pair disjoint observations without replacement in every category; skip odd tails."""
    g = group.flatten().long()
    r = torch.rand(len(g), device=g.device, generator=gen)
    p = torch.argsort(g.float() + r * 0.9)
    sorted_group = g[p]
    new = torch.ones_like(sorted_group, dtype=torch.bool)
    new[1:] = sorted_group[1:] != sorted_group[:-1]
    z = torch.arange(len(g), device=g.device)
    start = torch.cummax(torch.where(new, z, 0), dim=0).values
    rel = z - start
    other = (z + 1 - 2 * (rel % 2)).clamp(0, len(g) - 1)
    perm = torch.empty_like(p)
    perm[p] = p[other]
    valid = (g == g[perm]) & (cacheid != cacheid[perm]) & (g >= -1) & (perm != z)
    return perm, valid


def loss(model, data, mode, gen, eval_only):
    v, c, u, a, idx = [data[k] for k in ["v", "cat", "u", "aux", "idx"]]
    rs = slice(NX, NX + NH)
    ms = slice(NX + NH, NX + NH + NM)
    qs = slice(NX + NH + NM, None)
    _, s, h, b = model.structures(
        v[:, :NX], c[:, :NX], v[:, rs], c[:, rs], a[:, NQ:-1], u
    )
    if mode == "supervised":
        q = model.tokens(v[:, qs], c[:, qs])
        mask = c[:, qs] >= -1
        score = model.score(q, s, h, b, True) + model.nuisance(a[:, :NQ], a[:, -1])
        good = mask[:, 0] & mask[:, 1]
        score = score.masked_fill(~mask, -1e4)
        val = -score.log_softmax(1)[good, 0].mean()
        extra = [
            (score[good, 0:1] > score[good, 1:]).logical_and(mask[good, 1:]).sum(),
            mask[good, 1:].sum(),
            (score[good].argmax(1) == 0).sum(),
            good.sum(),
        ]
        return val, extra
    B = len(c)
    q = model.tokens(v[:, ms], c[:, ms])
    cats = c[:, ms]
    owners = torch.arange(B, device=c.device)[:, None].expand(-1, NM).flatten()
    p, valid = rival(cats, owners, gen)
    sc = model.score(q, s, h, b, False)
    bad = model.score(q.reshape(-1, q.shape[-1])[p].reshape_as(q), s, h, b, False)
    valid = valid.reshape_as(sc) & (
        idx[:, ms] != idx[:, ms].reshape(-1)[p].reshape_as(sc)
    )
    z = sc - bad
    # The second contrast holds the visible and withheld set fixed and only changes the buyer.
    hist_nonempty = (c[:, rs] >= -1).any(1)
    count = torch.zeros((B, 80), device=c.device)
    count.scatter_add_(
        1, (c[:, :NX].long() + 2).clamp(0, 79), (c[:, :NX] >= -1).float()
    )
    modecat = count.argmax(1)
    ph, ok = rival(modecat, torch.arange(B, device=c.device), gen)
    hswap = model.score(q, s, h[ph], b[ph], False)
    kept = ok & hist_nonempty & hist_nonempty[ph] & (cats >= -1).any(1)
    hgap = ((sc - hswap) * (cats >= -1)).sum(1) / (cats >= -1).sum(1).clamp_min(1)
    # Generate identical streams for real/sham, changing only the assigned outcomes.
    sign1 = torch.where(
        torch.rand(z.shape, device=z.device, generator=gen) > 0.5, 1.0, -1.0
    )
    sign2 = torch.where(
        torch.rand(hgap.shape, device=z.device, generator=gen) > 0.5, 1.0, -1.0
    )
    if mode == "sham" and not eval_only:
        z = z * sign1
        hgap = hgap * sign2
    obj = F.softplus(-z[valid]).mean() + 0.5 * F.softplus(-hgap[kept]).mean()
    return obj, [(z[valid] > 0).sum(), valid.sum(), (hgap[kept] > 0).sum(), kept.sum()]


def cycle(model, D, rows, mode, train, seed, bsize=384):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    r = np.random.default_rng(seed)
    order = r.permutation(rows)
    model.train(train)
    meter = torch.zeros(5, device="cuda", dtype=torch.float64)
    nstep = math.ceil(len(order) / bsize)
    if train:
        opt = torch.optim.AdamW(model.parameters(), lr=0.00075, weight_decay=0.003)
    before = time.monotonic()
    for number, k in enumerate(range(0, len(order), bsize)):
        ix = order[k : k + bsize]
        if len(ix) < 2:
            continue
        data = batch(D, ix)
        with torch.set_grad_enabled(train):
            value, metrics = loss(model, data, mode, gen, not train)
            if train:
                for pg in opt.param_groups:
                    pg["lr"] = 0.00075 * (
                        0.2 + 0.8 * (1 + math.cos(math.pi * number / nstep)) / 2
                    )
                opt.zero_grad(set_to_none=True)
                value.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()
        meter += torch.stack([value.detach() * len(ix), *metrics])
        if train and number % 300 == 299:
            print(mode, number + 1, nstep, round(time.monotonic() - before), flush=True)
    v = meter.cpu().numpy()
    return dict(
        loss=float(v[0] / len(order)),
        pairs_correct=int(v[1]),
        pairs=int(v[2]),
        accuracy=float(v[1] / v[2]),
        second_correct=int(v[3]),
        second_count=int(v[4]),
        second_accuracy=float(v[3] / v[4]),
        seconds=time.monotonic() - before,
    )


def execute(arms):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    ro, D = source()
    ts = ro["timestamp"].to_numpy()
    train = np.flatnonzero(ts <= CUT)
    held = np.random.default_rng(SEED).permutation(np.flatnonzero(ts > CUT))[:18432]
    for arm in arms:
        torch.manual_seed(SEED)
        m = SetRanker().cuda()
        audit = dict(
            arm=arm,
            source_train=len(train),
            source_held=len(held),
            parameters=sum(p.numel() for p in m.parameters()),
            device=torch.cuda.get_device_name(),
        )
        if arm != "direct":
            p = WORK / (arm + "-pre.pt")
            if p.exists():
                m.load_state_dict(torch.load(p, weights_only=True))
                audit.update(json.loads((WORK / (arm + "-pre.json")).read_text()))
            else:
                audit["pretrain"] = cycle(m, D, train, arm, True, SEED + 7)
                audit["pretrain_held"] = cycle(m, D, held, "real", False, SEED + 8)
                torch.save(m.state_dict(), p)
                (WORK / (arm + "-pre.json")).write_text(
                    json.dumps(audit, indent=2) + "\n"
                )
                print(arm, "pre", audit, flush=True)
        audit["action_train"] = cycle(m, D, train, "supervised", True, SEED + 9)
        audit["action_held"] = cycle(m, D, held, "supervised", False, SEED + 10)
        torch.save(m.state_dict(), WORK / (arm + "-action.pt"))
        (HERE / (arm + "-source.json")).write_text(json.dumps(audit, indent=2) + "\n")
        print(audit, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="*", default=ARMS)
    a = ap.parse_args()
    execute(a.arms)
