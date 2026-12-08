"""One-sided gradient projection for the archived E125 production-order auxiliary head."""

import gc
import math
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from ..dec04_neural.archive_model import ArchiveRanker
from ..dec05_e125_parity.archive import SRC
from ..dec05_e125_packed.panel import OUT as PACK, cropped, digest, json_out, load_pack
from ..dec05_e125_packed.train import state_hash, store

OUT = PACK.parent / "dec05_e125_pcgrad"
SEED = 512633
ARMS = ("click", "joint", "projected")
WEIGHT = 0.30


def source_panel(sizes):
    fidx = np.load(PACK / "fidx.npy")
    with np.load(PACK.parent / "dec04_shift/density.npz") as f:
        ids = f["ids"]
        lookup = np.searchsorted(ids, fidx)
        np.testing.assert_array_equal(ids[lookup], fidx)
        p = f["prandom"][lookup]
    rg = np.random.default_rng(SEED)
    rand = rg.choice(np.flatnonzero((sizes >= 50) & (p >= 0.9)), 480, replace=False)
    prod = np.zeros_like(rand)
    available = (p <= 0.1) & (sizes >= 50)
    # Exact raw slate length whenever available, otherwise closest, with uniform ties.
    for i, size in enumerate(sizes[rand]):
        elig = np.flatnonzero(available)
        diff = abs(sizes[elig] - size)
        prod[i] = rg.choice(elig[diff == np.min(diff)])
        available[prod[i]] = False
    both = np.r_[rand, prod]
    other = rg.choice(
        np.setdiff1d(np.arange(len(fidx)), both), 4096 - len(both), replace=False
    )
    selected = np.sort(np.r_[both, other])
    assert len(np.unique(selected)) == 4096
    oo = np.argsort(sizes[rand], kind="stable")
    np.save(OUT / "source-fidx.npy", fidx[selected])
    np.savez(OUT / "diagnostic-fidx.npz", random=fidx[rand[oo]], ordered=fidx[prod[oo]])
    return (
        selected,
        rand[oo],
        prod[oo],
        dict(
            feeds=len(selected),
            selected_fidx_sha256=digest(fidx[selected]),
            diagnostic_each=len(rand),
            random_min_probability=float(p[rand].min()),
            ordered_max_probability=float(p[prod].max()),
            median_raw_length=[float(np.median(sizes[a])) for a in (rand, prod)],
            maximum_paired_length_distance=int(np.abs(sizes[rand] - sizes[prod]).max()),
            source_all_known_val_test_buyers_excluded=True,
            source_checkpoint_saw_common20=True,
        ),
    )


def network():
    torch.manual_seed(SEED)
    m = ArchiveRanker()
    m.load_state_dict(torch.load(SRC, weights_only=True, map_location="cpu"))
    return m


def losses(m, b):
    s, aux = m(b, with_aux=True)
    mask = b.candidate_mask
    y = b.target.float()
    assert (y.sum(1) > 0).all()
    logp = F.log_softmax(s.float().masked_fill(~mask, -1e4), 1)
    click = (-(y * logp).sum(1) / y.sum(1)).mean()
    target = F.softmax(
        (-torch.log1p(b.position.float().clamp_min(0))).masked_fill(~mask, -1e4), 1
    )
    pos = (
        -(target * F.log_softmax(aux.float().masked_fill(~mask, -1e4), 1)).sum(1).mean()
    )
    return click, pos


def derivatives(click, pos, params):
    gc = torch.autograd.grad(click, params, retain_graph=True, allow_unused=True)
    ga = torch.autograd.grad(pos, params, allow_unused=True)
    sh = [(a, b) for a, b in zip(gc, ga) if a is not None and b is not None]
    dot, nc, na = [
        torch.stack([torch.vdot(a.flatten(), b.flatten()) for a, b in pairs])
        .sum()
        .item()
        for pairs in (sh, [(a, a) for a, _ in sh], [(b, b) for _, b in sh])
    ]
    assert nc > 0 and na > 0
    return gc, ga, dot, nc, na


def observation(dot, nc, na):
    cos = dot / math.sqrt(nc * na)
    return dict(
        cos=cos,
        conflict=bool(dot < 0),
        weighted_aux_to_primary=WEIGHT * math.sqrt(na / nc),
        removed_aux_fraction=max(-cos, 0),
        removed_relative_primary=WEIGHT * max(-dot / nc, 0),
    )


def summary(rows):
    return dict(
        batches=len(rows),
        conflict_batches=sum(r["conflict"] for r in rows),
        **{
            key: {
                "mean": float(np.mean([r[key] for r in rows])),
                "p50": float(np.median([r[key] for r in rows])),
                "p90": float(np.quantile([r[key] for r in rows], 0.9)),
            }
            for key in (
                "cos",
                "weighted_aux_to_primary",
                "removed_aux_fraction",
                "removed_relative_primary",
            )
        },
    )


def assign_grads(params, gc, ga, coef):
    for p, c, a in zip(params, gc, ga):
        if c is None:
            p.grad = None if a is None else WEIGHT * a
        elif a is None:
            p.grad = c
        else:
            p.grad = torch.add(c, a - coef * c, alpha=WEIGHT)


def diagnose(data, random, ordered):
    m = network().eval()
    params = list(m.parameters())
    records = {}
    # Pair same-length batches and use deterministic eval mode at frozen checkpoint.
    for name, panel in (("ordered", ordered), ("random", random)):
        obs = []
        for group in np.array_split(panel, 20):
            click, pos = losses(m, data.gather(group, with_positions=True))
            gc, ga, dot, nc, na = derivatives(click, pos, params)
            obs.append(observation(dot, nc, na))
            if len(obs) == 1:
                scalar = min(dot / nc, 0.0)
                shared = [
                    (c, a) for c, a in zip(gc, ga) if c is not None and a is not None
                ]
                post = sum(
                    torch.vdot(c.flatten(), (a - scalar * c).flatten()).item()
                    for c, a in shared
                )
                assert abs(post - max(dot, 0)) < 1e-4 * math.sqrt(nc * na)
            del gc, ga
        records[name] = dict(summary=summary(obs), by_batch=obs)
        print("diagnostic", name, records[name]["summary"], flush=True)
    json_out(OUT / "diagnostic.json", records)
    json_out(Path(__file__).with_name("diagnostic.json"), records)


def fit(data, batches, arm):
    path = OUT / arm
    path.mkdir(exist_ok=True)
    if (path / "fit.json").exists():
        return
    m = network().train()
    params = list(m.parameters())
    initial = state_hash(m)
    rng = torch.get_rng_state()
    opt = torch.optim.AdamW(params, lr=2e-5, weight_decay=0.0001)
    rows = []
    t = time.monotonic()
    for i, group in enumerate(batches):
        # Every arm receives the same dropout masks for this batch.
        torch.manual_seed(SEED + i + 1)
        opt.param_groups[0]["lr"] = 2.0e-5 * (
            0.1 + 0.9 * (1 + math.cos(math.pi * i / len(batches))) / 2
        )
        opt.zero_grad(set_to_none=True)
        click, pos = losses(m, data.gather(group, with_positions=True))
        if arm == "projected":
            gc, ga, dot, nc, na = derivatives(click, pos, params)
            assign_grads(params, gc, ga, min(dot / nc, 0.0))
            rows.append(observation(dot, nc, na))
        else:
            (click if arm == "click" else click + WEIGHT * pos).backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        assert torch.isfinite(norm)
        opt.step()
        if (i + 1) % 32 == 0:
            print(
                "fit",
                arm,
                i + 1,
                len(batches),
                round(time.monotonic() - t, 1),
                flush=True,
            )
    store(path / "final.pt", m.state_dict())
    record = dict(
        steps=len(batches),
        elapsed=round(time.monotonic() - t, 2),
        init_sha256=initial,
        init_rng_sha256=digest(rng.numpy()),
        stochastic_steps_seed=SEED,
        final_sha256=state_hash(m),
        gradient_statistics=summary(rows) if rows else None,
    )
    json_out(path / "fit.json", record)
    print("done", arm, record, flush=True)


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision("highest")
    OUT.mkdir(exist_ok=True)
    raw = load_pack(torch.device("cpu"))
    sel, r, o, meta = source_panel(raw.feed_sizes)
    data = cropped(raw, np.load(PACK / "cap-0.npy", mmap_mode="r"))
    del raw
    gc.collect()
    batches = data.plan_batches(sel, 4096, 32, True, np.random.default_rng(SEED))
    np.testing.assert_array_equal(np.sort(np.concatenate(batches)), sel)
    meta.update(
        source_checkpoint=str(SRC),
        training_candidates=int(data.feed_sizes[sel].sum()),
        batches=len(batches),
        batches_sha256=digest(np.concatenate(batches)),
        matched_batch_sizes=[len(b) for b in batches],
        seed=SEED,
        lr=2e-5,
        weight=WEIGHT,
        origin="Subset of unchanged packed49k, which already excludes known val/test buyers. Initial source epoch2 trained on the whole common20, including 4098 rows with known eval buyers.",
    )
    json_out(OUT / "panel.json", meta)
    if not (OUT / "diagnostic.json").exists():
        diagnose(data, r, o)
    for arm in ARMS:
        fit(data, batches, arm)


if __name__ == "__main__":
    main()
