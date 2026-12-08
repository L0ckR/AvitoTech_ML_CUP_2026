"""Protected early-val adaptation of our retrieved-history source checkpoint."""
import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
import torch

from . import train
from .evaluate import DATA, DATA_SHA, KEY, keyed_scores, sha, standardized
from .inputs import convert, new_model

EPOCHS, BATCH, SEED = 4, 64, 42
LR, DECAY, EMA = 5e-5, .02, .99


def fit_roster():
    if sha(DATA) != DATA_SHA:
        raise ValueError("Protected validation archive has changed")
    with np.load(DATA) as d:
        feed = d["f"][d["off"][:-1]]
        times = d["t"][d["off"][:-1]]
        fit = d["fit"]
        outside = d["cal"] | d["early"] | d["late"]
        if fit.sum() != 5006 or (fit & outside).any() or times[fit].max() >= times[outside].min():
            raise ValueError("Invalid protected training interval or count")
    pieces = {}
    uid = np.empty(feed.size, "i8")
    visited = np.zeros(feed.size, bool)
    for part in train.parts("val"):
        shard = train.Shard("val", part)
        ix = np.searchsorted(feed, shard.feed)
        if not np.array_equal(feed[ix], shard.feed) or visited[ix].any() or len(np.unique(ix)) != len(ix):
            raise ValueError("Native validation feed IDs do not match the protected archive")
        if not np.array_equal(times[ix], shard.timestamp):
            raise ValueError("Native validation times differ from the protected archive")
        visited[ix], uid[ix] = True, shard.uid
        pieces[int(part)] = np.flatnonzero(fit[ix])
    if not visited.all() or np.intersect1d(uid[fit & (uid > 0)], uid[outside & (uid > 0)]).size:
        raise ValueError("Training and calibration/outer feed or buyer isolation failed")
    return pieces, hashlib.sha256(feed[fit].astype("<i4").tobytes()).hexdigest()


def tune_only_top(model):
    model.eval()
    model.requires_grad_(False)
    layers = [model.cross_blocks[-1], model.set_blocks[-1], model.head, model.wide]
    if model.finetune_mlp is not None:
        layers.extend([model.finetune_mlp, model.domain])
    for layer in layers:
        layer.requires_grad_(True)
        layer.train()
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


def loss(model, batch, device):
    dense = model.dense_features(batch)
    with torch.autocast(device, dtype=torch.bfloat16):
        score = model(batch, dense)
    y = batch.target.masked_fill(~batch.candidate_mask, 0)
    log_prob = score.float().masked_fill(~batch.candidate_mask, -torch.inf).log_softmax(1)
    # Avoid 0 * -inf while retaining the full menu in the denominator.
    log_prob = log_prob.masked_fill(~batch.candidate_mask, 0)
    return -(y * log_prob).sum(1).div(y.sum(1).clamp_min(1)).sum()


def finetune(model, roster, bank, args, smoke=False, converter_for=None):
    learned = tune_only_top(model)
    params = list(learned.values())
    groups = {}
    for name, param in learned.items():
        decay = DECAY if param.ndim >= 2 else 0.
        scale = 10. if name.startswith("finetune_mlp.") else 1.
        group = groups.setdefault((decay, scale), {"params": [], "weight_decay": decay, "lr_scale": scale})
        group["params"].append(param)
    groups = list(groups.values())
    opt = torch.optim.AdamW(groups, lr=LR)
    feeds = sum(map(len, roster.values()))
    epochs, batch_size = (1, 2) if smoke else (EPOCHS, BATCH)
    per_epoch = math.ceil(feeds/batch_size)
    total = epochs * per_epoch
    warm = min(30, max(1, total//2))
    ema_start = max(1, math.ceil(.5*per_epoch))
    shadow = {}
    logs, steps = [], 0
    for epoch in range(epochs):
        rng = np.random.default_rng(SEED + epoch)
        torch.manual_seed(SEED + epoch)
        pending = consumed = 0
        total_loss = torch.zeros((), device=args.device)
        for part in rng.permutation(list(roster)):
            shard, block, lut = train.prepare("val", int(part), bank, args.device)
            make_batch = convert if converter_for is None else converter_for(shard)
            for ids in train.batches(shard, roster[part], args.microbatch, rng, True):
                start = 0
                while start < len(ids):
                    take = ids[start:start+batch_size-pending]
                    start += len(take)
                    objective = loss(model, make_batch(block, take, lut), args.device)
                    objective.backward()
                    total_loss += objective.detach()
                    pending += len(take)
                    consumed += len(take)
                    if pending < batch_size and consumed < feeds:
                        continue
                    steps += 1
                    phase = max(0., (steps-warm)/max(1, total-warm))
                    rate = LR * min(steps/warm, 1.) * (.5+.5*math.cos(math.pi*phase))
                    for group in opt.param_groups:
                        group["lr"] = rate * group["lr_scale"]
                    for p in params:
                        if p.grad is not None:
                            p.grad.div_(pending)
                    torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    pending = 0
                    with torch.no_grad():
                        if steps == ema_start:
                            shadow = {n:p.detach().clone() for n,p in learned.items()}
                        elif steps > ema_start:
                            for n, p in learned.items():
                                shadow[n].lerp_(p, 1.-EMA)
        if pending or consumed != feeds or steps != (epoch+1)*per_epoch:
            raise RuntimeError("Incomplete adaptation epoch")
        row = {"epoch":epoch+1, "feeds":consumed, "steps":steps, "listwise_loss":total_loss.item()/feeds}
        if not math.isfinite(row["listwise_loss"]):
            raise ValueError("Non-finite adaptation loss")
        logs.append(row)
        print("adapt", row, flush=True)
    with torch.no_grad():
        for k, p in learned.items():
            p.copy_(shadow[k])
    model.eval()
    return {"epochs":logs, "trainable_names":list(learned),
            "trainable_elements":sum(p.numel() for p in params), "ema_begin_step":ema_start}


def load_source(args):
    path = train.WORK / args.source / f"{args.step}.pt"
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["index"] != args.step:
        raise ValueError("Source checkpoint index differs from step")
    model = new_model(state["model"]["domain.weight"].shape[1])
    model.load_state_dict(state["model"], strict=True)
    return model.to(args.device).eval(), sha(path)


def half_mix(source, adapted, output, split):
    src = pl.read_parquet(source, columns=[*KEY, "score"]).sort(KEY)
    key = src.select(KEY)
    if len(src) != {"val":1_389_971, "test":2_904_806}[split] or key.is_duplicated().any():
        raise ValueError("Incomplete full-split forecasts for blending")
    b = src["score"].to_numpy()
    ft = keyed_scores(adapted, key)
    if b.dtype != np.float32 or not np.isfinite(b).all():
        raise ValueError("Invalid source forecast")
    f = key["feed_id"].to_numpy()
    off = np.r_[0, np.flatnonzero(f[1:] != f[:-1])+1, len(f)]
    pred = ((standardized(b, off)+standardized(ft, off))*.5).astype("f4")
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".partial", delete=False) as tmp:
        path = Path(tmp.name)
    try:
        key.with_columns(pl.Series("score", pred)).write_parquet(path)
        os.replace(path, output)
    finally:
        path.unlink(missing_ok=True)


def run(args):
    if args.smoke and args.device != "cpu":
        raise ValueError("Smoke tests run on CPU")
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    roster, roster_sha = fit_roster()
    if args.smoke:
        first = next(k for k,v in roster.items() if len(v) >= 4)
        model = new_model(32)
        frozen = {k:v.clone() for k,v in model.state_dict().items()}
        result = finetune(model, {first:roster[first][:4]}, train.vectors("val"), args, smoke=True)
        trainable = set(result["trainable_names"])
        changed = [k for k,v in model.state_dict().items() if not torch.equal(v, frozen[k])]
        if not changed or any(k not in trainable for k in changed):
            raise AssertionError("Smoke training changed frozen tensors or no score weights")
        print("CPU smoke", len(changed), "trainable tensors changed", roster_sha)
        return
    model, source_sha = load_source(args)
    width = model.config.d_model
    name = f"{args.source}-ft50"
    job = train.WORK / name
    job.mkdir(parents=True, exist_ok=True)
    ck = job / f"{args.step}.pt"
    bank = None
    if not ck.exists():
        if args.inference_only:
            raise FileNotFoundError(ck)
        bank = train.get_bank("val", args.bank_mode, args.device)
        log = finetune(model, roster, bank, args)
        state = dict(source_sha=source_sha, fit_feed_sha=roster_sha, seed=SEED, lr=LR,
                     ema=EMA, batch=BATCH, weight_decay=DECAY, model=model.state_dict(), **log)
        with tempfile.NamedTemporaryFile(dir=job, delete=False) as tmp:
            torch.save(state, tmp)
        Path(tmp.name).replace(ck)
        note = {k:v for k,v in state.items() if k != "model"}
        (job / f"{args.step}-adapt.json").write_text(json.dumps(note, indent=2)+"\n")
        if args.predict != "val":
            del bank
            bank = None
    state = torch.load(ck, map_location="cpu", weights_only=True)
    if state["source_sha"] != source_sha or state["fit_feed_sha"] != roster_sha:
        raise ValueError("Adapted checkpoint lineage differs")
    if args.predict:
        split = args.predict
        if bank is None:
            bank = train.get_bank(split, args.bank_mode, args.device)
        # Keep these raw forecasts separate from candidate releases and from the trainer's output.
        frozen, _ = load_source(args)
        source_name = f"{args.source}-ftref"
        ft_name = f"{args.source}-ftonly"
        train.predict(frozen, split, bank, source_name, args.step, args)
        del frozen
        model.load_state_dict(state["model"], strict=True)
        train.predict(model, split, bank, ft_name, args.step, args)
        dest = train.PRED / f"{name}-{args.step}-{split}.parquet"
        sources = [train.PRED / f"{key}-{args.step}-{split}.parquet" for key in (source_name, ft_name)]
        half_mix(*sources, dest, split)
        receipt = dict(source_sha=source_sha, adapted_sha=sha(ck), fit_feed_sha=roster_sha,
                       width=width, weights=[.5,.5], sources={p.name:sha(p) for p in sources}, output_sha=sha(dest))
        (job / f"{args.step}-{split}-blend.json").write_text(json.dumps(receipt, indent=2)+"\n")
        print("mixed", dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="retr16-muon42")
    parser.add_argument("--step", type=int, default=128)
    parser.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    parser.add_argument("--bank-mode", choices=("mmap", "device"), default="mmap")
    parser.add_argument("--microbatch", type=int, default=16)
    parser.add_argument("--predict", choices=("val","test"))
    parser.add_argument("--inference-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
