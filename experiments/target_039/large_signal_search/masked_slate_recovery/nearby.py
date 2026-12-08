"""Partial set reconstruction against disjoint semantic nearest-neighbour slates."""

import hashlib
import json
import time
import numpy as np
from .model import torch, F, SetRanker
from .data import HERE, WORK, CUT, NX, NH, NQ, NM
from .source import source, cycle, SEED, batch
from .audit import cosine_scores

ARMS = ["close_real", "close_sham"]


def features(ro, D):
    n = len(ro)
    v = np.empty((n, 128), "f4")
    dom = np.empty(n, "i4")
    for k in range(0, n, 2048):
        sl = slice(k, k + 2048)
        x = torch.from_numpy(D["v"][sl, :NX].copy()).cuda().float()
        c = torch.from_numpy(D["cat"][sl, :NX].copy()).cuda().long()
        mask = c >= -1
        v[sl] = (
            F.normalize((F.normalize(x, dim=-1) * mask[:, :, None]).sum(1), dim=-1)
            .cpu()
            .numpy()
        )
        counts = torch.zeros((len(c), 80), device="cuda")
        counts.scatter_add_(1, (c + 2).clamp(0, 79), mask.float())
        dom[sl] = counts.argmax(1).cpu().numpy()
    return v, dom


def pair_groups(v, groups, selected):
    n_left = 0
    pairs = []
    qual = []
    for group in np.unique(groups[selected]):
        ids = selected[groups[selected] == group]
        N = len(ids)
        if N < 2:
            continue
        x = torch.from_numpy(v[ids]).cuda().half()
        best_idx = []
        best_scores = []
        for k in range(0, N, 384):
            sim = x[k : k + 384] @ x.T
            ar = torch.arange(len(sim), device="cuda")
            sim[ar, k + ar] = -10.0
            scores, idx = sim.topk(min(8, N - 1), 1)
            best_idx.append(idx.cpu().numpy())
            best_scores.append(scores.float().cpu().numpy())
        idx = np.concatenate(best_idx)
        scores = np.concatenate(best_scores)
        K = idx.shape[1]
        order = np.argsort(-scores.ravel(), kind="stable")
        used = np.zeros(N, "?")
        aa = []
        bb = []
        q = []
        for ind in order:
            a, j = divmod(int(ind), K)
            b = idx[a, j]
            if not used[a] and not used[b]:
                used[a] = used[b] = True
                aa.append(ids[a])
                bb.append(ids[b])
                q.append(scores[a, j])
        p = np.asarray([aa, bb], "i4").T
        if len(q):
            pairs.append(p)
            qual.append(np.asarray(q, "f4"))
        n_left += (~used).sum()
    pair = np.concatenate(pairs)
    q = np.concatenate(qual)
    assert np.unique(pair).size == pair.size
    return (
        pair,
        q,
        dict(
            rows=len(selected),
            paired=int(pair.size),
            pairs=len(pair),
            unassigned=int(len(selected) - pair.size),
            median_visible_cos=float(np.median(q)),
            p10_visible_cos=float(np.quantile(q, 0.1)),
            pair_sha256=hashlib.sha256(pair.tobytes()).hexdigest(),
        ),
    )


def prepare(ro, D):
    v, dom = features(ro, D)
    ts = ro["timestamp"].to_numpy()
    sz = D["aux"][:, -1]
    groups = dom * 10 + np.digitize(sz, [11, 31, 51, 81, 120, 180, 250])
    train = np.flatnonzero(ts <= CUT)
    held = np.random.default_rng(SEED).permutation(np.flatnonzero(ts > CUT))[:18432]
    allp = {}
    stats = {}
    for k, sel in [("train", train), ("held", held)]:
        pairs, similarity, stats[k] = pair_groups(v, groups, sel)
        allp[k] = pairs
    np.savez(WORK / "close-pairs.npz", **allp)
    (HERE / "nearby-pairs.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats, flush=True)


def matching(c, idx):
    # jth withheld item of a category matches only the jth of that category in its partner.
    T = c.shape[1]
    j = torch.arange(T, device=c.device)
    occ = ((c[:, :, None] == c[:, None, :]) & (j[None, :] <= j[:, None])).sum(-1)
    cand = (c[::2, :, None] == c[1::2, None, :]) & (
        occ[::2, :, None] == occ[1::2, None, :]
    )
    cand &= (c[::2, :, None] >= -1) & (idx[::2, :, None] != idx[1::2, None, :])
    return cand.any(-1), cand.to(torch.int8).argmax(-1)


def contrast(model, d, arm, gen, analytic=False):
    v, c, u, a, idx = [d[k] for k in ["v", "cat", "u", "aux", "idx"]]
    B = len(c)
    p = torch.arange(B, device=v.device) ^ 1
    hs = slice(NX, NX + NH)
    ms = slice(NX + NH, NX + NH + NM)
    y, cat, who = v[:, ms], c[:, ms], idx[:, ms]
    avail, j = matching(cat, who)
    if analytic:
        x = F.normalize(v[:, :NX].float(), dim=-1)
        h = F.normalize(v[:, hs].float(), dim=-1)
        q = F.normalize(y.float(), dim=-1)

        def tool(qobs, k, hh):
            return cosine_scores(
                qobs, cat >= -1, x[k], c[k, :NX] >= -1
            ) + 0.5 * cosine_scores(qobs, cat >= -1, h[hh], c[hh, hs] >= -1)

        own = torch.arange(B, device=v.device)
        s = tool(q, own, own)
        sw = tool(q, p, p)
        sh = tool(q, own, p)
    else:
        _, s0, h, b = model.structures(
            v[:, :NX], c[:, :NX], v[:, hs], c[:, hs], a[:, NQ:-1], u
        )
        q = model.tokens(y, cat)
        s = model.score(q, s0, h, b, False)
        sw = model.score(q, tuple(z[p] for z in s0), h[p], b[p], False)
        sh = model.score(q, s0, h[p], b[p], False)
    # Ownership cancels every function that depends only on one candidate or one slate.
    gain = s - sw
    adv = gain[::2] + gain[1::2].gather(1, j)
    common = (s - sh) * (cat >= -1)
    hgap = common.sum(1) / (cat >= -1).sum(1).clamp_min(1)
    good = (cat >= -1).any(1) & (c[:, hs] >= -1).any(1)
    hg = good[::2] & good[1::2]
    hb = hgap[::2] + hgap[1::2]
    asgn = torch.where(
        torch.rand((len(adv), 1), device=v.device, generator=gen) > 0.5, 1.0, -1.0
    )
    ah = torch.where(
        torch.rand(hb.shape, device=v.device, generator=gen) > 0.5, 1.0, -1.0
    )
    if arm == "close_sham":
        adv = adv * asgn
        hb = hb * ah
    loss = F.softplus(-adv[avail]).mean() + 0.5 * F.softplus(-hb[hg]).mean()
    return loss, [(adv[avail] > 0).sum(), avail.sum(), (hb[hg] > 0).sum(), hg.sum()]


def train_near(m, D, pairs, arm, train, analytic=False):
    from math import ceil, cos, pi

    seed = SEED + 7 if train else SEED + 8
    ordr = np.random.default_rng(seed).permutation(len(pairs))
    gen = torch.Generator(device="cuda").manual_seed(seed)
    m.train(train)
    opt = (
        torch.optim.AdamW(m.parameters(), lr=0.00075, weight_decay=0.003)
        if train
        else None
    )
    meter = torch.zeros(5, device="cuda", dtype=torch.float64)
    before = time.monotonic()
    nstep = ceil(len(pairs) / 192)
    for step, k in enumerate(range(0, len(ordr), 192)):
        r = pairs[ordr[k : k + 192]].ravel()
        d = batch(D, r)
        with torch.set_grad_enabled(train):
            val, met = contrast(m, d, arm, gen, analytic)
            if train:
                for pg in opt.param_groups:
                    pg["lr"] = 0.00075 * (0.2 + 0.8 * (1 + cos(pi * step / nstep)) / 2)
                opt.zero_grad(set_to_none=True)
                val.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 3.0)
                opt.step()
        meter += torch.stack([val.detach() * len(r), *met])
    v = meter.cpu().numpy()
    return dict(
        loss=float(v[0] / pairs.size),
        pairs=int(v[2]),
        pair_accuracy=float(v[1] / v[2]),
        histories=int(v[4]),
        history_accuracy=float(v[3] / v[4]),
        seconds=time.monotonic() - before,
    )


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    ro, D = source()
    if not (WORK / "close-pairs.npz").exists():
        prepare(ro, D)
    paired = np.load(WORK / "close-pairs.npz")
    ts = ro["timestamp"].to_numpy()
    tr = np.flatnonzero(ts <= CUT)
    he = np.random.default_rng(SEED).permutation(np.flatnonzero(ts > CUT))[:18432]
    for arm in ARMS:
        torch.manual_seed(SEED)
        m = SetRanker().cuda()
        diag = {
            "raw": train_near(m, D, paired["held"], "real", False, True),
            "training": train_near(m, D, paired["train"], arm, True),
            "held": train_near(m, D, paired["held"], "real", False),
        }
        torch.save(m.state_dict(), WORK / (arm + "-pre.pt"))
        print(arm, diag, flush=True)
        diag["action_train"] = cycle(m, D, tr, "supervised", True, SEED + 9)
        diag["action_held"] = cycle(m, D, he, "supervised", False, SEED + 10)
        (HERE / (arm + "-source.json")).write_text(json.dumps(diag, indent=2) + "\n")
        torch.save(m.state_dict(), WORK / (arm + "-action.pt"))


if __name__ == "__main__":
    main()
