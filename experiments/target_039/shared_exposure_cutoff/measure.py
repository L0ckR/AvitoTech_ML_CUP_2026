"""Paired conditional action likelihoods with identical examination marginals."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
import torch
from torch.nn import functional as F

from experiments.neural_fulltrain_20261117.compare import digest, ordinal, paired_bootstrap, per_feed_ndcg
from experiments.target_039.production_coverage.full_compare import load_reference


CACHE = Path("/tmp/avito-observation-neural-039")
RAW = Path("/tmp/avito-model-plan/real_val")
ARCHIVE = Path("/tmp/avito-fulltrain/results/train-r02")
SID = Path("solution/sid-next-item-20261118/per_feed.parquet")
FIT_END = 1790110848
SEEDS = (666, 42)
ARMS = ("independent", "shared")
ALL_VISIBLE_MASS = .35
KEYS = ("feed_id", "item_id")


def conditional_loglikelihood(z, y, valid, arm):
    """Action likelihood given at least one retained positive."""
    step = torch.arange(z.shape[1], device=z.device)[None, :]
    size = valid.sum(1, keepdim=True)
    mass = (1 - ALL_VISIBLE_MASS) / size.to(z.dtype)
    log_no_action = F.logsigmoid(-z)
    if arm == "independent":
        survival = 1 - mass * step
        probability = (survival.clamp(min=0) * z.sigmoid()).clamp(1e-9, 1 - 1e-7)
        negative = torch.log1p(-probability).masked_fill(~valid, 0)
        numerator = torch.where(y, probability.log(), negative).masked_fill(~valid, 0).sum(1)
        denominator = torch.log(-torch.expm1(negative.sum(1)).clamp(max=-1e-12))
    elif arm == "shared":
        depth_mass = mass + ALL_VISIBLE_MASS * (step == size - 1).to(z.dtype)
        log_depth = depth_mass.log().masked_fill(~valid, -torch.inf)
        deepest = torch.where(y, step, -1).max(1, keepdim=True).values
        curve = torch.where(y, F.logsigmoid(z), log_no_action).masked_fill(~valid, 0).cumsum(1)
        numerator = torch.logsumexp(log_depth.masked_fill(step < deepest, -torch.inf) + curve, 1)
        no_action = log_no_action.masked_fill(~valid, 0).cumsum(1)
        any_action = torch.log(-torch.expm1(no_action).clamp(max=-1e-12))
        denominator = torch.logsumexp(log_depth + any_action, 1)
    else:
        raise ValueError(f"Unknown examination model {arm}")
    return numerator - denominator


def verify_likelihoods():
    z = torch.tensor([-.9, .23, -.36, .17], dtype=torch.float64, requires_grad=True)
    x = z.detach().sigmoid().numpy()
    n = len(x)
    prior = np.full(n, (1 - ALL_VISIBLE_MASS) / n)
    prior[-1] += ALL_VISIBLE_MASS
    marginal = np.cumsum(prior[::-1])[::-1]
    validation = {}
    for arm in ARMS:
        probabilities = {}
        for y in itertools.product((0, 1), repeat=n):
            array = np.asarray(y)
            if arm == "independent":
                p = np.prod(np.where(array, x * marginal, 1 - x * marginal))
            else:
                p = sum(prior[k - 1] * np.prod(np.where(array[:k], x[:k], 1 - x[:k]))
                        for k in range(1, n + 1) if not array[k:].any())
            probabilities[y] = p
        normalizer = 1 - probabilities[(0,) * n]
        errors, gradient_errors = [], []
        for labels, p in probabilities.items():
            if not any(labels):
                continue
            y = torch.tensor([labels], dtype=torch.bool)
            valid = torch.ones_like(y)
            value = conditional_loglikelihood(z[None], y, valid, arm)[0]
            errors.append(abs(float(value.detach()) - np.log(p / normalizer)))
            padded = conditional_loglikelihood(F.pad(z[None], (0, 2)), F.pad(y, (0, 2)),
                                               F.pad(valid, (0, 2)), arm)[0]
            torch.testing.assert_close(value, padded, rtol=0, atol=1e-12)
            derivative = torch.autograd.grad(value, z)[0]
            for index in range(n):
                delta = torch.zeros_like(z)
                delta[index] = 1e-5
                hi = conditional_loglikelihood((z.detach() + delta)[None], y, valid, arm)[0]
                lo = conditional_loglikelihood((z.detach() - delta)[None], y, valid, arm)[0]
                gradient_errors.append(abs(float(derivative[index]) - float((hi - lo) / (2e-5))))
        if max(errors) > 1e-12 or max(gradient_errors) > 1e-8:
            raise RuntimeError(f"Enumeration or gradient check failed for {arm}: {max(errors)}, {max(gradient_errors)}")
        validation[arm] = {"log_probability_error":max(errors), "gradient_error":max(gradient_errors)}
    return validation


def feed_offsets(frame):
    ids = frame["feed_id"].to_numpy()
    start = np.r_[0, np.flatnonzero(np.diff(ids)) + 1]
    lengths = np.diff(np.r_[start, len(ids)])
    if len(start) != frame["feed_id"].n_unique():
        raise ValueError("Cache is not contiguous by feed")
    return start, lengths


def cached(name):
    x = np.load(CACHE / f"{name}.npy", allow_pickle=False, mmap_mode="r")
    frame = pl.read_parquet(CACHE / f"{name}.parquet")
    if x.shape != (len(frame), 128):
        raise ValueError("Invalid hidden-row alignment")
    return frame, x


def source_data(names, blocked_users):
    inputs, targets, offsets = [], [], []
    for name in names:
        frame, hidden = cached(name)
        starts, widths = feed_offsets(frame)
        pos, y, raw, user = (frame[k].to_numpy() for k in ("pos","target","raw","user_id"))
        blocked = np.isin(user[starts], blocked_users)
        for start, width in zip(starts[~blocked], widths[~blocked], strict=True):
            indices = np.arange(start, start + width)
            maximum = pos[indices].max()
            terminal = maximum - 2 if maximum < 30 else maximum
            kept = indices[pos[indices] != terminal]
            kept = kept[np.argsort(pos[kept])]
            if len(kept) < 2 or not y[kept].any():
                continue
            inputs.append(np.asarray(hidden[kept], dtype=np.float32))
            targets.append(y[kept].astype(bool))
            offsets.append(raw[kept].astype(np.float32) - raw[kept].mean())
    return list(zip(inputs, targets, offsets, strict=True))


def source_batch(data, indices, center, spread):
    size = [len(data[i][1]) for i in indices]
    x = np.zeros((len(indices), max(size), len(center)), np.float32)
    y = np.zeros(x.shape[:2], bool)
    raw = np.zeros(x.shape[:2], np.float32)
    for row, index in enumerate(indices):
        h, t, p = data[index]
        length = len(t)
        x[row, :length] = np.clip((h - center) / spread, -8, 8)
        y[row, :length] = t
        raw[row, :length] = p
    valid = np.arange(x.shape[1])[None, :] < np.asarray(size)[:, None]
    return tuple(torch.from_numpy(a) for a in (x, y, raw, valid))


def source_fit(data, held, center, spread, arm, seed):
    batch_size = 128
    rng = np.random.default_rng(seed)
    head = torch.nn.Linear(128,1)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.fill_(-4)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.015, weight_decay=.005)
    steps = 0
    for _ in range(8):
        order = rng.permutation(len(data))
        for start in range(0, len(order), batch_size):
            x, y, raw, valid = source_batch(data, order[start:start+batch_size], center, spread)
            optimizer.zero_grad(set_to_none=True)
            prediction = raw + head(x).squeeze(-1)
            loss = -conditional_loglikelihood(prediction, y, valid, arm).mean() + .005 * head.weight.square().sum()
            if not loss.isfinite():
                raise ValueError("Nonfinite source likelihood")
            loss.backward()
            optimizer.step()
            steps += 1
    source_loss = {name:0. for name in ARMS}
    with torch.no_grad():
        for start in range(0, len(held), batch_size):
            ids = np.arange(start,min(start+batch_size,len(held)))
            x, y, raw, valid = source_batch(held,ids,center,spread)
            prediction = raw + head(x).squeeze(-1)
            for name in ARMS:
                source_loss[name] -= float(conditional_loglikelihood(prediction,y,valid,name).sum()) / len(held)
    return head.weight.detach().numpy().reshape(-1), {"held_loss_under":source_loss,"steps":steps,
                                                       "intercept":float(head.bias.detach())}


def target_fit(frame, hidden, prior):
    starts, counts = feed_offsets(frame)
    groups = np.repeat(np.arange(len(starts)),counts)
    target = frame["target"].to_numpy().astype(np.float32)
    target /= np.repeat(np.add.reduceat(target,starts),counts)
    offset = frame["raw"].to_numpy()

    def assess(w):
        q = offset + hidden @ w.astype(np.float32)
        q -= np.maximum.reduceat(q,starts)[groups]
        z = np.exp(q)
        denom = np.add.reduceat(z,starts)
        nll = (np.log(denom) - np.add.reduceat(target*q,starts)).mean(dtype=np.float64)
        grad = hidden.T @ ((z / denom[groups] - target) / len(starts))
        delta = w-prior
        return nll + .005*np.dot(delta,delta), grad + .01*delta

    fit = minimize(assess,prior.astype(np.float64),method="L-BFGS-B",jac=True,
                   options={"maxiter":160,"gtol":2e-6,"ftol":1e-11})
    if not fit.success and np.abs(fit.jac).max() > 1e-4:
        raise ValueError(f"Randomized readout failed to converge: {fit.message}")
    return fit.x.astype(np.float32),int(fit.nit)


def run(threads):
    torch.set_num_threads(threads)
    toy = verify_likelihoods()
    reference, meta, base, r02_ndcg, incumbent, _ = load_reference(RAW, ARCHIVE, SID)
    frame, x = cached("validation")
    fit = frame["timestamp"].to_numpy() <= FIT_END
    held = frame.filter(~fit)
    held_users = held.filter(pl.col("user_id")>0)["user_id"].unique().to_numpy()
    fit &= ~np.isin(frame["user_id"].to_numpy(),held_users)
    fit_rows = frame.filter(fit)
    if fit_rows["feed_id"].n_unique()!=7533:
        raise ValueError("Randomized fit coverage changed")
    p = source_data([f"production-{i}" for i in range(3)], held_users)
    check = source_data(["production-3"], held_users)
    shapes = [len(y) for _,y,_ in p]
    features = np.concatenate([a for a,_,_ in p])
    center = features.mean(0,dtype=np.float64).astype(np.float32)
    spread = features.std(0,dtype=np.float64).astype(np.float32).clip(1e-5)
    del features
    fit_hidden = np.clip((x[fit]-center)/spread,-8,8)
    held_mask = frame["timestamp"].to_numpy()>FIT_END
    eval_hidden = np.clip((x[held_mask]-center)/spread,-8,8)
    order = held.select(*KEYS).with_row_index("idx").sort(KEYS)["idx"].to_numpy()
    eval_keys = held[order].select(*KEYS,"target").cast(reference.select(*KEYS,"target").schema)
    if not eval_keys.equals(reference.select(*KEYS,"target")):
        raise ValueError("Official holdout labels or keys differ")
    feed,item,truth = (reference[k].to_numpy() for k in (*KEYS,"target"))
    scores, reports = {}, {}
    for seed in SEEDS:
        for arm in ARMS:
            prior,row = source_fit(p,check,center,spread,arm,seed)
            adapted,it = target_fit(fit_rows,fit_hidden,prior)
            reports[f"{seed}_{arm}"] = {**row,"target_iterations":it,
                                        "source_weight_l2":float(np.linalg.norm(prior))}
            print(json.dumps({"seed":seed,"arm":arm,**reports[f"{seed}_{arm}"]}),flush=True)
            for phase,w in (("P",prior),("R",adapted)):
                logits = (held["raw"].to_numpy() + eval_hidden @ w)[order]
                scores.setdefault(f"{arm}_{phase}",[]).append(ordinal(feed,item,logits))
    weight,_ = target_fit(fit_rows,fit_hidden,np.zeros(128,np.float32))
    logits = (held["raw"].to_numpy()+eval_hidden @ weight)[order]
    scores["only_R"] = [ordinal(feed,item,logits)]
    gate = meta["sid_active"].to_numpy()
    values = {"sid":incumbent,"r02":r02_ndcg}
    for arm, parts in scores.items():
        rank = ordinal(feed,item,np.mean(parts,axis=0))
        values[arm] = per_feed_ndcg(feed,truth,rank)[1]
        blend = per_feed_ndcg(feed,truth,ordinal(feed,item,3*base+rank))[1]
        values[f"preserve_{arm}"] = np.where(gate,incumbent,blend)
    contrast = [
        ("shared_P","independent_P"),("shared_R","independent_R"),
        ("shared_R","only_R"),("shared_R","r02"),
        ("preserve_shared_R","preserve_independent_R"),("preserve_shared_R","sid"),
        ("preserve_shared_R","preserve_only_R"),
    ]
    early = meta["tuning"].to_numpy()
    group = meta["user_cluster"].to_numpy()
    validation = {}
    for name,m in (("early",early),("late",~early)):
        validation[name] = {"feeds":int(m.sum()),
                            "ndcg":{k:float(v[m].mean()) for k,v in values.items()},
                            "contrasts":{f"{a}_vs_{b}":paired_bootstrap((values[a]-values[b])[m],group[m])
                                         for a,b in contrast}}
    return {"protocol_sha256":digest(Path(__file__).with_name("protocol.json")),
            "cache_manifest_sha256":digest(CACHE/"manifest.json"),
            "numerical_verification":toy,"source_fit_feeds":len(p),"source_fit_candidates":sum(shapes),
            "source_holdout_feeds":len(check),"randomized_fit_feeds":fit_rows["feed_id"].n_unique(),
            "validated_candidate_keys":len(eval_keys),"training":reports,"validation":validation}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    report = run(args.threads)
    partial = args.output.with_suffix(".json.partial")
    partial.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    partial.replace(args.output)
