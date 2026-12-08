"""Optimize a ranker for one adaptation step across consecutive randomized windows."""

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.func import functional_call

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.target_039.domain_heads.measure import (
    CACHE,
    FIT_END,
    KEYS,
    R02,
    TUNE_END,
    FeedLoss,
    checked_scores,
    fit,
    listnet,
    load_part,
    normalize,
    ordinal,
    paired_bootstrap,
    per_feed_ndcg,
    position_blocks,
)

SID = ROOT / "solution/sid-next-item-20261118/per_feed.parquet"
SEEDS = (666, 2026)
INNER = 0.12
R_BATCH = 32
P_BATCH = 16
CYCLES = 2
ARMS = ("pooled", "stop_gradient", "meta", "reverse_meta")


def pack(frame, hidden, fixed):
    slate = FeedLoss(frame)
    return {
        "hidden": hidden,
        "fixed": fixed.astype(np.float32),
        "target": slate.target,
        "count": slate.counts,
        "starts": slate.starts,
    }


def source():
    parts = [load_part(CACHE, f"production-{i}") for i in range(3)]
    p_frame = pl.concat([f for f, _ in parts])
    p_hidden = np.concatenate([x for _, x in parts])
    r_frame, r_hidden = load_part(CACHE, "validation")
    after = r_frame["timestamp"].to_numpy() > FIT_END
    held = r_frame.filter(after)
    protected = held.filter(pl.col("user_id") > 0)["user_id"].unique().to_numpy()
    used_p = ~np.isin(p_frame["user_id"].to_numpy(), protected)
    used_r = ~after & ~np.isin(r_frame["user_id"].to_numpy(), protected)
    p, r = p_frame.filter(used_p), r_frame.filter(used_r)
    if [v["feed_id"].n_unique() for v in (p, r, held)] != [2302, 7533, 6880]:
        raise ValueError("Expected the production and randomized feed cohorts")
    if p["timestamp"].max() >= r["timestamp"].min() or r["timestamp"].max() >= held["timestamp"].min():
        raise ValueError("Training data violates production/randomized time separation")
    x_p = p_hidden[used_p]
    mu = x_p.mean(axis=0, dtype=np.float64).astype(np.float32)
    sigma = x_p.std(axis=0, dtype=np.float64).astype(np.float32).clip(min=1e-5)
    raw = p["raw"].to_numpy()
    nuisance = position_blocks(p, raw, float(FeedLoss(p).center(raw).std()))["offset"]
    _, b, position = fit(p, np.empty((len(p), 0), np.float32), raw, nuisance=nuisance)
    groups = (
        pack(p, normalize(x_p, mu, sigma), raw + nuisance @ b),
        pack(r, normalize(r_hidden[used_r], mu, sigma), r["raw"].to_numpy()),
        pack(held, normalize(r_hidden[after], mu, sigma), held["raw"].to_numpy()),
    )
    return groups, r["timestamp"].to_numpy()[groups[1]["starts"]], held, position


def clock_blocks(ts):
    ordered, count = np.unique(ts, return_counts=True)
    cumulative = np.cumsum(count)
    split = [ordered[np.abs(cumulative - len(ts) * j / 5).argmin()] for j in range(1, 5)]
    mark = np.searchsorted(split, ts, side="left")
    blocks = tuple(np.flatnonzero(mark == j) for j in range(5))
    if any(not len(g) for g in blocks):
        raise ValueError("Every consecutive window must contain eligible feeds")
    if any(ts[a].max() >= ts[b].min() for a, b in zip(blocks[:-1], blocks[1:])):
        raise ValueError("An episode overlaps the next chronological window")
    return blocks


def randomized_cycle(values, need, rng):
    repeat = int(np.ceil(need / len(values)))
    return np.concatenate([rng.permutation(values) for _ in range(repeat)])[:need]


def make_plan(blocks, n_p, seed):
    rng = np.random.default_rng(seed)
    windows = [*zip(blocks[:3], blocks[1:4])]
    each_cycle = sum(int(np.ceil(max(len(a), len(b)) / R_BATCH)) for a, b in windows)
    p_draw = randomized_cycle(np.arange(n_p), CYCLES * each_cycle * P_BATCH, rng).reshape(-1, P_BATCH)
    plan = []
    for _ in range(CYCLES):
        subplan = []
        for earlier, later in windows:
            size = int(np.ceil(max(len(earlier), len(later)) / R_BATCH)) * R_BATCH
            a = randomized_cycle(earlier, size, rng).reshape(-1, R_BATCH)
            b = randomized_cycle(later, size, rng).reshape(-1, R_BATCH)
            subplan.extend(zip(a, b))
        plan.extend(subplan[i] for i in rng.permutation(len(subplan)))
    packed = [(a, b, p) for (a, b), p in zip(plan, p_draw, strict=True)]
    batches = np.concatenate([np.r_[a, b, p] for a, b, p in packed])
    checksum = hashlib.sha256(batches.tobytes()).hexdigest()
    return packed, checksum


class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(128, 48), nn.LayerNorm(48), nn.GELU(), nn.Linear(48, 1, bias=False)
        )
        nn.init.zeros_(self.projection[-1].weight)

    def forward(self, hidden):
        return self.projection(hidden).reshape(-1)


def batch(pack, chosen):
    sizes = pack["count"][chosen]
    group = np.repeat(np.arange(len(chosen)), sizes)
    first = np.r_[0, sizes.cumsum()[:-1]]
    offset = np.arange(len(group)) - first[group]
    rows = pack["starts"][chosen][group] + offset
    x, z, y = (torch.from_numpy(pack[k][rows]) for k in ("hidden", "fixed", "target"))
    return x, z, y, torch.from_numpy(group), len(chosen)


def loss(net, draw, parameters=None):
    x, z, y, group, count = draw
    residual = net(x) if parameters is None else functional_call(net, parameters, (x,))
    return listnet(z + residual, y, group, count)


def run_episodes(model, p, r, plan, arm):
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
    params = dict(model.named_parameters())
    query_before, query_after, outer = [], [], []
    for support, query, production in plan:
        support_batch, query_batch, production_batch = (
            batch(r, support), batch(r, query), batch(p, production)
        )
        support_loss = loss(model, support_batch)
        p_loss = loss(model, production_batch)
        if arm == "pooled":
            query_loss = loss(model, query_batch)
            before = query_loss.detach()
        else:
            gradient = torch.autograd.grad(
                support_loss, tuple(params.values()), create_graph=arm == "meta",
                retain_graph=True,
            )
            update = {
                name: value - INNER * grad
                for (name, value), grad in zip(params.items(), gradient, strict=True)
            }
            query_loss = loss(model, query_batch, update)
            with torch.no_grad():
                before = loss(model, query_batch)
        objective = 0.375 * (support_loss + query_loss) + 0.25 * p_loss
        opt.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        query_before.append(float(before))
        query_after.append(float(query_loss.detach()))
        outer.append(float(objective.detach()))
    return {
        "updates": len(plan), "mean_outer_loss": float(np.mean(outer)),
        "mean_query_loss_before": float(np.mean(query_before)),
        "mean_query_loss_used_for_training": float(np.mean(query_after)),
    }


def adapt(model, r, indices):
    opt = torch.optim.SGD(model.parameters(), lr=INNER)
    opt.zero_grad(set_to_none=True)
    total = 0.0
    for start in range(0, len(indices), 64):
        take = indices[start : start + 64]
        fit_loss = loss(model, batch(r, take))
        scaled = fit_loss * (len(take) / len(indices))
        total += float(scaled.detach())
        scaled.backward()
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(),2.0))
    opt.step()
    return {"feeds": len(indices), "single_step_support_loss": total, "gradient_norm": norm}


@torch.inference_mode()
def outputs(model,h):
    values = [model(torch.from_numpy(h["hidden"][i:i+16384])).numpy()
              for i in range(0,len(h["hidden"]),16384)]
    score = h["fixed"] + np.concatenate(values)
    stable = score - np.repeat(np.maximum.reduceat(score,h["starts"]), h["count"])
    nll = np.log(np.add.reduceat(np.exp(stable),h["starts"]))
    nll -= np.add.reduceat(h["target"] * stable,h["starts"])
    return score, nll


def evaluate(meta, result):
    order = meta.select(KEYS).with_row_index("row").sort(KEYS)["row"].to_numpy()
    frame = meta[order].with_columns(pl.col(KEYS).cast(pl.Int64),
                                     (pl.col("timestamp") <= TUNE_END).alias("tuning"))
    f, i, y = (frame[col].to_numpy() for col in (*KEYS,"target"))
    ids, starts, widths = np.unique(f, return_index=True, return_counts=True)
    initial = checked_scores(R02 / "ensemble-validation.parquet",frame,labels=True)["score"].to_numpy()
    r02 = per_feed_ndcg(f,y,initial)[1]
    p = pl.read_parquet(SID).sort("feed_id")
    np.testing.assert_array_equal(p["feed_id"].to_numpy(),ids)
    np.testing.assert_allclose(p["r02"].to_numpy(),r02,atol=1e-12,rtol=0)
    gate = (widths >= 51) & (widths <=119)
    sid = np.where(gate,p["deployment_behavioral"].to_numpy(),r02)
    metrics = {"r02":r02,"sid":sid}
    by_seed = {}
    for arm in ARMS:
        for state in ("before","after"):
            name = f"{arm}_{state}"
            ranks = [ordinal(f,i,val[arm][state][0][order]) for val in result.values()]
            score = ordinal(f,i,np.mean(ranks,axis=0,dtype=np.float64))
            metrics[name] = per_feed_ndcg(f,y,score)[1]
            by_seed[name] = {
                seed: per_feed_ndcg(f,y,ranks[j])[1] for j,seed in enumerate(result)
            }
            mix = ordinal(f,i,3 * initial + score)
            metrics[f"sid_{name}"] = np.where(gate,sid,per_feed_ndcg(f,y,mix)[1])
    meta_ids = meta["feed_id"].to_numpy()
    pos = np.flatnonzero(np.r_[True,np.diff(meta_ids)!=0])
    read_order = np.argsort(meta_ids[pos], kind="stable")
    np.testing.assert_array_equal(meta_ids[pos][read_order], ids)
    nll = {
        f"{arm}_{state}": np.mean([inputs[arm][state][1][read_order] for inputs in result.values()],0)
        for arm in ARMS for state in ("before","after")
    }
    user = frame["user_id"].to_numpy()[starts]
    ids = np.where(user>0,user,-1-ids.astype(np.int64))
    early = frame["tuning"].to_numpy()[starts]
    if (int(early.sum()), int((~early).sum())) != (2069, 4811):
        raise ValueError("Unexpected official evaluation waves")
    contrasts = (
        ("meta_after","pooled_after"),("meta_after","stop_gradient_after"),
        ("meta_after","reverse_meta_after"),
        ("meta_before","pooled_before"),("meta_after","meta_before"),
        ("meta_after","r02"),
        ("sid_meta_after","sid_pooled_after"),("sid_meta_after","sid_stop_gradient_after"),
        ("sid_meta_after","sid_reverse_meta_after"),
        ("sid_meta_after","sid"),
    )
    return {
        wave: {"feeds": int(mask.sum()),
               "ndcg": {k: float(v[mask].mean()) for k,v in metrics.items()},
               "listnet": {k: float(v[mask].mean()) for k,v in nll.items()},
               "single_seed_after_ndcg": {
                   arm: {str(seed): float(m[mask].mean()) for seed,m in by_seed[f"{arm}_after"].items()}
                   for arm in ARMS
               },
               "delta": {f"{a}_minus_{b}": paired_bootstrap(
                   (metrics[a]-metrics[b])[mask],ids[mask]) for a,b in contrasts}}
        for wave,mask in (("early",early),("late",~early))
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, help="Destination for the aggregate report JSON")
    args = cli.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    (p,r,h), times, meta, position = source()
    windows = clock_blocks(times)
    training = {}
    result = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        initial = Ranker()
        plan, checksum = make_plan(windows, len(p["count"]),seed)
        records = {}
        result[seed] = {}
        for arm in ARMS:
            live = copy.deepcopy(initial)
            schedule = [(q, s, p_batch) for s, q, p_batch in plan] if arm == "reverse_meta" else plan
            rule = "meta" if arm == "reverse_meta" else arm
            fit_note = run_episodes(live, p, r, schedule, rule)
            before = outputs(live, h)
            adapt_note = adapt(live, r, windows[-1])
            after = outputs(live, h)
            result[seed][arm] = {"before":before,"after":after}
            records[arm] = {"episode_training":fit_note,"adaptation":adapt_note}
            print(seed,arm,records[arm],flush=True)
        training[str(seed)] = {"plan_sha256": checksum,"arms":records}
    report = {
        "config": {
            "p_fit_feeds": len(p["count"]), "r_fit_feeds": len(r["count"]),
            "inner_step": INNER, "seeds": SEEDS, "threads":3,
            "episodes_cycles": CYCLES,
            "windows": [{"feeds":len(g),"first":int(times[g].min()),"last":int(times[g].max())}
                        for g in windows],
        },
        "position_offset_fit":position,
        "training":training,
        "evaluation":evaluate(meta,result),
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
