"""Comparable actual-pair logistic updates with per-pair transport weights on both whole r02s."""

import json
import math
import time
import hashlib
import numpy as np
import polars as pl
from .data import HERE, WORK, canonical, torch, digest, write, build
from torch.nn import functional as F
from neural_model import ranking_loss
from ..order_selected_r02.run import val_source, scores
from ..organic_choices.evaluate import baselines
from ..choice_expert.evaluate import ranked_metrics

ARMS = ("ordinary", "true", "shuffled")
SEEDS = (42, 666)


def batch_plan(size, ids, seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(ids)
    groups = []
    for k in range(0, len(perm), 1024):
        sub = perm[k : k + 1024]
        sub = sub[np.argsort(size[sub] // 16, kind="stable")]
        groups.extend(sub[k : k + 64] for k in range(0, len(sub), 64))
    return [groups[j] for j in rng.permutation(len(groups))]


def get_pairs(z, indices, arm, device="cuda"):
    o = z["offsets"]
    length = o[indices + 1] - o[indices]
    flat = (
        np.repeat(o[indices], length)
        + np.arange(length.sum())
        - np.repeat(np.r_[0, length.cumsum()[:-1]], length)
    )
    owner = np.repeat(np.arange(len(indices)), length)
    a, b = z["positive"][flat], z["negative"][flat]
    return tuple(
        torch.from_numpy(x).to(device)
        for x in [owner, a.astype("i8"), b.astype("i8"), z["weight"][arm][flat]]
    )


def weighted_pair_loss(scores, batch_pairs, feed_count):
    owner, positive, negative, weights = batch_pairs
    scores = scores.float()
    margin = scores[owner, positive] - scores[owner, negative]
    return (F.softplus(-margin) * weights).sum() / feed_count


def stage(model, z, plan, arm, seed):
    start = time.monotonic()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    total = np.zeros(3)
    nr = len(plan)
    for step, rows in enumerate(plan):
        scale = 0.2 + 0.8 * (1 + math.cos(math.pi * step / nr)) / 2
        for pg in opt.param_groups:
            pg["lr"] = 0.0001 * scale
        opt.zero_grad(set_to_none=True)
        for j in range(0, len(rows), 16):
            ids = rows[j : j + 16]
            torch.manual_seed(seed * 10_000_000 + step * 4 + j // 16)
            b = canonical.device_batch(
                [z["shards"][s][int(k)] for s, k in z["loc"][ids]], "cuda"
            )
            bp = get_pairs(z, ids, arm)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(b)
            loss = weighted_pair_loss(pred, bp, len(rows))
            loss.backward()
            total += [loss.detach().item() * len(rows), len(ids), len(bp[0])]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if (step + 1) % 225 == 0:
            print(
                "prod",
                seed,
                arm,
                step + 1,
                "/",
                nr,
                round(time.monotonic() - start),
                flush=True,
            )
    assert round(total[1]) == 45001 and round(total[2]) == 458271
    return dict(
        seconds=time.monotonic() - start,
        feeds=int(total[1]),
        pairs=int(total[2]),
        mean_loss=float(total[0] / total[1]),
        steps=len(plan),
        visit_digest=hashlib.sha256(
            z["feed"][np.concatenate(plan)].astype("<i4").tobytes()
        ).hexdigest(),
    )


def validation():
    d, h, outer = val_source(canonical.load_state(42))
    gold, ok, _, _, _ = baselines()
    f, t, u = [gold[k].to_numpy() for k in ("feed_id", "timestamp", "user_id")]
    st = np.r_[0, np.flatnonzero(np.diff(f)) + 1]
    tc = np.sort(t[st][ok[st]])[np.count_nonzero(ok[st]) * 2 // 3]
    tuning = ok & (t >= tc)
    ad = ok & (t < tc) & ~np.isin(u, u[tuning & (u > 0)])
    ids = d.feeds["feed_id"].to_numpy()
    train = np.flatnonzero(np.isin(ids, np.unique(f[ad])))
    inner = np.flatnonzero(np.isin(ids, np.unique(f[tuning])))
    assert (len(train), len(inner)) == (5006, 2524)
    pix = np.concatenate([np.arange(d.offsets[k], d.offsets[k + 1]) for k in inner])
    ik = (
        d.keys[pix]
        .with_columns(
            pl.Series("target", d.targets.numpy()[pix].astype("i1")),
            pl.Series("idx", pix),
        )
        .sort("feed_id", "item_id")
    )
    assert (
        ik.drop("idx")
        .cast(
            gold.filter(pl.Series(tuning)).select("feed_id", "item_id", "target").schema
        )
        .equals(gold.filter(pl.Series(tuning)).select("feed_id", "item_id", "target"))
    )
    return d, h, outer, train, inner, ik


def adapt(m, d, ids, seed):
    m.train()
    size = np.diff(d.offsets) + np.diff(d.history_offsets)
    opt = torch.optim.AdamW(m.parameters(), lr=0.0001, weight_decay=0.01)
    steps = 0
    vis = []
    losses = []
    start = time.monotonic()
    for epoch in range(2):
        plan = batch_plan(size, ids, seed + 4413 + epoch)
        for rows in plan:
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(rows), 16):
                torch.manual_seed(seed * 10_000_000 + 3_000_000 + steps * 4 + j // 16)
                ix = rows[j : j + 16]
                b = canonical.device_batch([d[int(k)] for k in ix], "cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    score = m(b)
                    loss = ranking_loss(
                        score, b["target"], b["candidate_padding"], kind="listnet"
                    )
                (loss * len(ix) / len(rows)).backward()
                losses.append((loss.item(), len(ix)))
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            steps += 1
            vis.extend(rows)
    assert len(vis) == 10012 and len(set(vis)) == 5006
    return dict(
        seconds=time.monotonic() - start,
        steps=steps,
        feeds=len(vis),
        unique_feeds=len(set(vis)),
        mean_loss=float(
            np.average(np.asarray(losses)[:, 0], weights=np.asarray(losses)[:, 1])
        ),
        visit_digest=hashlib.sha256(
            d.feeds["feed_id"].to_numpy()[vis].astype("<i4").tobytes()
        ).hexdigest(),
    )


def score_stage(m, d, outer, inner, seed, arm, phase):
    h, o = outer
    ix, keys = inner
    out = scores(m, d, h, o)
    si = scores(m, d, ix, keys)
    np.save(WORK / f"{phase}-{arm}-{seed}.npy", out)
    np.save(WORK / f"inner-{phase}-{arm}-{seed}.npy", si)
    nd = ranked_metrics(
        si, *(keys[k].to_numpy() for k in ["feed_id", "item_id", "target"])
    )[0]
    return dict(
        official_rows=len(out),
        inner_feeds=len(nd),
        inner_standalone_full=float(nd.mean()),
        official_predictions_sha256=digest(WORK / f"{phase}-{arm}-{seed}.npy"),
    )


def main():
    canonical.set_libraries("cuda")
    d, h, ok, train, inner, ik = validation()
    ok.drop("idx").write_parquet(WORK / "keys.parquet")
    ik.drop("idx").write_parquet(WORK / "inner-keys.parquet")
    z = build()
    audits = []
    for seed in SEEDS:
        ck = canonical.TEACHER / f"seed-{seed}/pretrained.pt"
        p = torch.load(ck, map_location="cpu", weights_only=True)
        d.set_normalization(p["normalization"])
        for shard in z["shards"]:
            shard.set_normalization(p["normalization"])
        plan = batch_plan(z["n"], np.arange(len(z["n"])), seed + 20261120)
        assert len(plan) == 704
        for arm in ARMS:
            card = HERE / f"{arm}-{seed}.json"
            if card.exists() and (WORK / f"adapted-{arm}-{seed}.npy").exists():
                audits.append(json.loads(card.read_text()))
                continue
            m = canonical.model_from(p, "cuda")
            fresh = WORK / f"fresh-{arm}-{seed}.pt"
            first = WORK / f"fresh-{arm}-{seed}.json"
            if fresh.exists() and first.exists():
                m.load_state_dict(
                    torch.load(fresh, map_location="cuda", weights_only=True)
                )
                stats = json.loads(first.read_text())
            else:
                a = stage(m, z, plan, arm, seed)
                mv = {k: v.detach().cpu() for k, v in m.state_dict().items()}
                a["changed_native_tensors"] = sum(
                    not torch.equal(v, p["state_dict"][k]) for k, v in mv.items()
                )
                assert a["changed_native_tensors"] == 46
                torch.save(mv, fresh)
                stats = dict(
                    seed=seed,
                    arm=arm,
                    source_checkpoint_sha256=digest(ck),
                    source=a,
                    fresh=score_stage(m, d, (h, ok), (inner, ik), seed, arm, "fresh"),
                )
                write(first, stats)
            stats["random_training"] = adapt(m, d, train, seed)
            stats["adapted"] = score_stage(
                m, d, (h, ok), (inner, ik), seed, arm, "adapted"
            )
            torch.save(
                {k: v.detach().cpu() for k, v in m.state_dict().items()},
                WORK / f"adapted-{arm}-{seed}.pt",
            )
            write(card, stats)
            audits.append(stats)
            print("done", seed, arm, stats, flush=True)
    for seed in SEEDS:
        part = [a for a in audits if a["seed"] == seed]
        for stage_name in ["source", "random_training"]:
            assert len(set(a[stage_name]["visit_digest"] for a in part)) == 1
    write(HERE / "training.json", audits)
    from .evaluate import main as evaluate

    evaluate()


if __name__ == "__main__":
    main()
