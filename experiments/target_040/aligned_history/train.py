"""Paired ranker training on the official Parquets. Run with the MIT repository on PYTHONPATH."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import polars as pl
import torch

from experiments.target_039.large_signal_search.retrieved_history_ranker import domain
from experiments.target_039.large_signal_search.retrieved_history_ranker.batching import budgeted_batches
from experiments.target_039.large_signal_search.retrieved_history_ranker.history import compact_block
from experiments.target_039.large_signal_search.retrieved_history_ranker.inputs import convert, new_model
from experiments.target_039.large_signal_search.retrieved_history_ranker.muon import make_optimizers
from experiments.target_039.large_signal_search.retrieved_history_ranker.train import (
    apply_statistics, learn_shard, moments, optimizer_batches)
from experiments.target_039.large_signal_search.sequential_transducer.batches import GPUBlock
from ..raw_shards import load_shard, vectors
from .model import align

FIT_END = 1790110848


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def shard_paths(raw, split):
    files = sorted((raw / split / "impressions").glob("part-*.parquet"))
    if not files:
        raise FileNotFoundError(f"Missing official {split} Parquets under {raw}")
    return files


def combined_validation(raw, out):
    parts = shard_paths(raw, "val")
    if len(parts) != 64:
        raise ValueError("Official val requires 64 shards")
    combined = out / "part-00000-val.parquet"
    if not combined.exists():
        tmp = combined.with_suffix(".tmp")
        pl.scan_parquet(parts).sink_parquet(tmp)
        tmp.replace(combined)
    val = load_shard(raw, "val", combined)
    if len(val) != 14423 or len(val.iid) != 1389971:
        raise ValueError("Incomplete official validation")
    return val


def randomized_epoch(model, opts, shard, block, bank, eligible, epoch, epochs, args):
    rng = np.random.default_rng(args.seed + epoch)
    torch.manual_seed(args.seed * 777 + epoch)
    model.train()
    loss_total = torch.zeros((), device=args.device)
    for ids_list in optimizer_batches(budgeted_batches(shard, eligible, args.microbatch, rng, True)):
        size = sum(map(len, ids_list))
        for opt in opts:
            opt.zero_grad(set_to_none=True)
            for g in opt.param_groups:
                g["lr"] = 0.0007 * (0.25 + 0.75 * (1 + np.cos(np.pi * epoch / epochs)) / 2)
        for ids in ids_list:
            batch = convert(block, ids, bank)
            dense = model.dense_features(batch)
            with torch.autocast(args.device, dtype=torch.bfloat16):
                logits = model(batch, dense)
            logp = logits.float().masked_fill(~batch.candidate_mask, -1e4).log_softmax(1)
            loss = -(batch.target * logp).sum(1) / batch.target.sum(1).clamp_min(1)
            (loss.sum() / size).backward()
            loss_total += loss.detach().sum()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        for opt in opts:
            opt.step()
    return float(loss_total) / len(eligible)


@torch.inference_mode()
def predict(model, shard, block, bank, args):
    scores = np.full(len(shard.iid), np.nan, dtype="f4")
    model.eval()
    ids = np.arange(len(shard))
    for selected in budgeted_batches(shard, ids, args.microbatch, np.random.default_rng(42), False):
        batch = convert(block, selected, bank)
        dense = model.dense_features(batch)
        with torch.autocast(args.device, dtype=torch.bfloat16):
            logits = model(batch, dense)
        rows = batch.candidate_row[batch.candidate_mask].cpu().numpy()
        scores[rows] = logits[batch.candidate_mask].float().cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite or missing candidate scores")
    return pl.DataFrame({"feed_id": np.repeat(shard.feed, shard.size), "item_id": shard.iid, "score": scores})


def run(args):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / "training.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    domain.CACHE = args.output / "policy"
    val = combined_validation(args.raw, args.output)
    val_bank = torch.tensor(vectors(args.raw, "val"), device=args.device)
    vb = GPUBlock(val, args.device)
    if args.source == "val":
        later = val.uid[val.timestamp > FIT_END]
        eligible = np.flatnonzero((val.timestamp <= FIT_END) & ~np.isin(val.uid, later[later > 0]))
        if len(eligible) != 7533:
            raise ValueError("Unexpected randomized fit roster")
        plan = list(range(args.epochs))
    else:
        paths = shard_paths(args.raw, "train")
        if len(paths) != 512:
            raise ValueError("Official train requires 512 shards")
        bank = vectors(args.raw, "train")
        test_uid = pl.scan_parquet(shard_paths(args.raw, "test")).select("user_id").collect()["user_id"].to_numpy()
        all_uid = np.r_[val.uid, test_uid]
        excluded = np.unique(all_uid[all_uid > 0])
        plan = np.concatenate([np.random.default_rng(8320 + e).permutation(len(paths))
                               for e in range(args.epochs)]).tolist()
    code_hash = hashlib.sha256(Path(__file__).read_bytes() + Path(__file__).with_name("model.py").read_bytes())
    config = dict(arms=args.arms, source=args.source, seed=args.seed, epochs=args.epochs, plan=plan,
                  microbatch=args.microbatch, code=code_hash.hexdigest(), device=args.device)
    models, opts = {}, {}
    for arm in args.arms:
        torch.manual_seed(args.seed)
        model = new_model()
        models[arm] = (align(model) if arm == "aligned" else model).to(args.device)
        opts[arm] = make_optimizers(models[arm])
    checkpoint = args.output / "resume.pt"
    records, steps = [], {arm: 0 for arm in models}
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=args.device, weights_only=False)
        if state["config"] != config:
            raise ValueError("Existing run configuration differs")
        for arm in models:
            models[arm].load_state_dict(state["models"][arm])
            for opt, stored in zip(opts[arm], state["opts"][arm], strict=True):
                opt.load_state_dict(stored)
        records, steps = state["records"], state["steps"]
    for j in range(len(records), min(args.stop, len(plan))):
        start = monotonic()
        if args.source == "train":
            shard = load_shard(args.raw, "train", paths[plan[j]])
            block, lut = compact_block(shard, bank, args.device)
            eligible = np.flatnonzero(~np.isin(shard.uid, excluded))
            probabilities = domain.exploration(shard)
        else:
            shard, block, lut = val, vb, val_bank
        if j == 0:
            stats = moments(next(iter(models.values())), shard, block, lut, eligible, args)
            for model in models.values():
                apply_statistics(model, *stats)
        row = dict(milestone=j+1, part=int(plan[j]), feeds=len(eligible),
                   candidates=int(shard.size[eligible].sum()), arms={})
        for arm, model in models.items():
            if args.source == "val":
                loss = randomized_epoch(model, opts[arm], shard, block, lut, eligible, j, args.epochs, args)
            else:
                steps[arm], _, loss = learn_shard(model, opts[arm], steps[arm], j, len(plan),
                                                  shard, block, lut, probabilities, eligible, args)
            row["arms"][arm] = dict(click_loss=loss)
        row["elapsed_seconds"] = monotonic() - start
        records.append(row)
        state = dict(config=config, records=records, steps=steps, models={k:m.state_dict() for k,m in models.items()},
                     opts={k:[o.state_dict() for o in group] for k,group in opts.items()})
        temp = checkpoint.with_suffix(".tmp")
        torch.save(state, temp)
        temp.replace(checkpoint)
        write_json(args.output / "progress.json", dict(config=config, steps=steps, records=records))
        print(json.dumps(row), flush=True)
        if j + 1 in args.evaluate:
            for arm, model in models.items():
                path = args.output / f"{arm}-{j+1}-val.parquet"
                dest = path.with_suffix(".tmp")
                predict(model, val, vb, val_bank, args).write_parquet(dest)
                dest.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", choices=["val", "train"], required=True)
    parser.add_argument("--arms", choices=["cosine","aligned"], nargs="+", default=["cosine","aligned"])
    parser.add_argument("--seed", type=int, default=93)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--stop", type=int, default=4)
    parser.add_argument("--evaluate", type=int, nargs="+", default=[4])
    parser.add_argument("--microbatch", type=int, default=64)
    parser.add_argument("--device", choices=["cuda","cpu"], default="cuda")
    parser.set_defaults(normalization="independent")
    run(parser.parse_args())
