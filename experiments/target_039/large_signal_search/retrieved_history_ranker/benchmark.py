"""Profile complete 128-feed training steps after warm-up using real source slates.

The dry run checks all nine complete batching plans and executes three small
CPU-only training steps. It produces no estimate of GPU throughput.
"""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import train
from .batching import PAD_LIMIT, split_padded
from .domain import exploration
from .inputs import convert, new_model
from .muon import make_optimizers

BANDS = {"short": (17, 32), "medium": (65, 96), "long": (161, 192)}
CAPS = (24, 64, 128)
PHASES = ("convert", "dense", "forward_loss", "backward", "adamw", "muon")


class Timings:
    def __init__(self, device):
        self.gpu = device == "cuda"
        self.intervals = {name: [] for name in PHASES}

    def mark(self):
        if self.gpu:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            return event
        return time.perf_counter()

    def add(self, name, begin, end):
        self.intervals[name].append((begin, end))

    def seconds(self):
        if self.gpu:
            return {name: sum(a.elapsed_time(b) for a,b in intervals)/1000.
                    for name, intervals in self.intervals.items()}
        return {name: sum(b-a for a,b in intervals) for name, intervals in self.intervals.items()}


class DenseTimedModel:
    """Use the unmodified train_loss and separate its dense feature calculation."""
    def __init__(self, model, timings):
        self.model, self.timings = model, timings
        self.dense_end = None

    def dense_features(self, batch):
        begin = self.timings.mark()
        dense = self.model.dense_features(batch)
        self.dense_end = self.timings.mark()
        self.timings.add("dense", begin, self.dense_end)
        return dense

    def __call__(self, *args, **kwargs):
        return self.model(*args, **kwargs)


class TimedOptimizer:
    """Delegate the actual train.update call to the production optimizer."""
    def __init__(self, optimizer, name, timings):
        self.optimizer, self.name, self.timings = optimizer, name, timings
        self.param_groups = optimizer.param_groups

    def step(self):
        begin = self.timings.mark()
        self.optimizer.step()
        self.timings.add(self.name, begin, self.timings.mark())

    def zero_grad(self, **kwargs):
        self.optimizer.zero_grad(**kwargs)


def describe(shard, chunks):
    ids = np.concatenate(chunks)
    if np.unique(ids).size != len(ids):
        raise ValueError("Duplicate feeds within an optimizer step")
    widths = [int(shard.size[g].max()) for g in chunks]
    slots = [len(g)*w for g,w in zip(chunks,widths)]
    if max(slots) > PAD_LIMIT:
        raise ValueError("Padded candidate limit exceeded")
    return dict(feeds=len(ids), candidate_rows=int(shard.size[ids].sum()), length_min=int(shard.size[ids].min()),
                length_max=max(widths), microbatch_feeds=[len(g) for g in chunks], padded_slots=slots,
                history_widths=[int(shard.hlen[g].max()) for g in chunks])


def one_step(model, optimizers, parts, block, lut, probability, timings, step, normalization):
    timed_model = DenseTimedModel(model,timings)
    timed_opts = [TimedOptimizer(o, name, timings) for o, name in zip(optimizers, ("adamw","muon"), strict=True)]
    size = sum(map(len,parts))
    denom = train.EFFECTIVE_BATCH if normalization == "independent" else size
    prod_mass = (1.-probability[np.concatenate(parts)]).sum()
    factor = denom / max(float(prod_mass), 1.) if normalization == "independent" else 1.
    total_loss = torch.zeros((),device=lut.device)
    for ids in parts:
        begin = timings.mark()
        batch = convert(block, ids, lut, probability)
        timings.add("convert", begin, timings.mark())
        loss, main = train.train_loss(timed_model, batch, .5, factor)
        begin = timings.mark()
        timings.add("forward_loss", timed_model.dense_end, begin)
        loss.backward()
        timings.add("backward", begin, timings.mark())
        total_loss += main
    # The absolute LR is irrelevant to timing. Keep the real normalization,
    # grad clipping, two optimizers, zero_grad and one update per 128 real feeds.
    train.update(model, timed_opts, denom, step, .5, 1)
    return total_loss


def measure(shard, rows, block, lut, probability, args, width):
    desc = describe(shard, rows)
    model = new_model(width).to(args.device).train()
    torch.manual_seed(20261120)
    opts = make_optimizers(model)
    for j in range(args.warmup):
        one_step(model, opts, rows, block, lut, probability, Timings(args.device), j, args.normalization)
    if args.device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    timing = Timings(args.device)
    start = time.perf_counter()
    for j in range(args.steps):
        total_loss = one_step(model, opts, rows, block, lut, probability, timing, j+args.warmup, args.normalization)
    if args.device == "cuda":
        torch.cuda.synchronize()
    wall = time.perf_counter()-start
    phase = timing.seconds()
    mean_loss = float(total_loss.item()/desc["feeds"])
    if not np.isfinite(mean_loss):
        raise ValueError("Nonfinite source loss on timing data")
    return dict(**desc, warmup_steps=args.warmup, timed_steps=args.steps, seconds=wall,
                feeds_per_second=desc["feeds"]*args.steps/wall, last_loss=mean_loss,
                phase_ms_per_step={k:v*1000/args.steps for k,v in phase.items()},
                unassigned_wall_ms_per_step=(wall-sum(phase.values()))*1000/args.steps,
                peak_gpu_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if args.device=="cuda" else None,
                peak_gpu_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if args.device=="cuda" else None)


def main(args):
    if args.dry_run and args.device != "cpu":
        raise ValueError("Use --device cpu --dry-run")
    if args.device == "cpu" and not args.dry_run:
        raise ValueError("Use --dry-run for CPU checks")
    if args.warmup < 1 or args.steps < 1:
        raise ValueError("At least one warm-up and one timed update are required")
    torch.set_num_threads(2)
    torch.manual_seed(20261120)
    torch.set_float32_matmul_precision("high")
    stamp = time.perf_counter()
    gpu = None
    if args.device == "cuda":
        free, total = torch.cuda.mem_get_info()
        # Fit within actual remaining memory even if another process is visible.
        fraction = min(.85, .9*free/total)
        torch.cuda.set_per_process_memory_fraction(fraction)
        gpu = dict(name=torch.cuda.get_device_name(), total_mib=total/2**20,
                   free_before_mib=free/2**20, process_fraction=fraction)
    shard, block, lut = train.prepare("train", args.part, train.vectors("train"), args.device)
    probability = exploration(shard)
    excluded = np.unique(np.concatenate([train.Shard("val", k).uid for k in train.parts("val")]))
    valid = ~np.isin(shard.uid, excluded[excluded>0])
    if gpu:
        torch.cuda.synchronize()
    report = dict(device=args.device, dry_run=args.dry_run, card=gpu, shard=args.part,
                  shard_setup_seconds=time.perf_counter()-stamp, max_slots=PAD_LIMIT,
                  normalization=args.normalization, effective_batch=train.EFFECTIVE_BATCH, strata={})
    for n, (label,(low,high)) in enumerate(BANDS.items()):
        pool = np.flatnonzero(valid & (shard.size>=low) & (shard.size<=high))
        rng = np.random.default_rng(39172+n)
        ids = rng.choice(pool, size=train.EFFECTIVE_BATCH, replace=False)
        table = {}
        for size in CAPS:
            rows = list(split_padded(shard.size, ids, size))
            np.testing.assert_array_equal(np.concatenate(rows), ids)
            table[str(size)] = {"plan":describe(shard,rows)}
            if not args.dry_run:
                try:
                    torch.manual_seed(20261120)
                    table[str(size)]["profile"] = measure(shard,rows,block,lut,probability,args,128)
                    print(label, size, "feeds/s", round(table[str(size)]["profile"]["feeds_per_second"],1),flush=True)
                except torch.OutOfMemoryError as e:
                    table[str(size)]["oom"] = str(e).splitlines()[0]
                    print(label,size,"memory limit",flush=True)
                gc.collect()
                torch.cuda.empty_cache()
        if args.dry_run:
            from argparse import Namespace
            dry_args = Namespace(**{**vars(args),"warmup":1,"steps":1})
            profile = measure(shard,[ids[:2]],block,lut,probability,dry_args,32)
            table["cpu_smoke"] = {k:v for k,v in profile.items() if k not in ("feeds_per_second",)}
            print(label, "CPU step on two actual feeds", profile["last_loss"], flush=True)
        report["strata"][label] = table
    if not args.dry_run:
        report["fastest_cap_per_band"] = {}
        for name, cases in report["strata"].items():
            ok = [(int(k), v["profile"]["feeds_per_second"]) for k,v in cases.items() if "profile" in v]
            report["fastest_cap_per_band"][name] = max(ok, key=lambda p:p[1])[0] if ok else None
    output = args.output or Path(__file__).with_name("benchmark-"+args.device+".json")
    output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(output,flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    cli.add_argument("--dry-run",action="store_true")
    cli.add_argument("--warmup",type=int,default=1)
    cli.add_argument("--steps",type=int,default=2)
    cli.add_argument("--part",type=int,default=0)
    cli.add_argument("--normalization",choices=("joint","independent"),default="joint")
    cli.add_argument("--output",type=Path)
    main(cli.parse_args())
