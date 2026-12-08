"""Fit, validate and score one pre-specified 16-shard pair; both arms resume together."""
import argparse
import fcntl
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from .adapter import CollabInput, expand_model
from .. import evaluate as ev
from .. import seed_pool, train
from ..domain import exploration
from ..muon import make_optimizers

HERE = Path(__file__).resolve().parent
WORK = train.WORK / "collab_input" / "muon42-64-plus16"
SOURCE = train.WORK / "full-retrieval-muon42" / "64.pt"
SOURCE_SHA = "b3481170f79cc4f5f06fc2330538f80ceebe0ffbb186d9557ee73b713d85a1d7"
START, STOP, SOURCE_STEPS, SEED = 64, 80, 3100, 42
PAIR = ("real", "zero")


class BoundRanker(torch.nn.Module):
    """The ordinary source training loop calls this view only for the bound shard."""
    def __init__(self, ranker, graph, control):
        super().__init__()
        self.ranker = ranker
        self.graph = graph
        self.control = control

    def dense_features(self, batch):
        return self.ranker.dense_features(self.graph.augment(batch, control=self.control))

    def forward(self, batch, dense, with_position_scores=False):
        return self.ranker(batch, dense, with_position_scores=with_position_scores)


def initial(device):
    if ev.sha(SOURCE) != SOURCE_SHA:
        raise ValueError("The pinned source checkpoint has changed")
    state = torch.load(SOURCE, map_location="cpu", weights_only=True)
    args = SimpleNamespace(seed=SEED, order_seed=SEED, parts=512, epochs=10)
    plan = train.order(args)
    config = state["config"]
    if (state["index"] != START or config["seed"] != SEED or config["microbatch"] != 128
            or config["objective"] != "click+order/independent" or not np.array_equal(config["plan"], plan)
            or len(set(plan[:STOP])) != STOP):
        raise ValueError("Unexpected source trajectory or overlapping pilot shards")
    source = train.new_model()
    source.load_state_dict(state["model"], strict=True)
    models = {name: expand_model(source).to(device) for name in PAIR}
    opts = {name: make_optimizers(model) for name, model in models.items()}
    recipe = dict(source_sha=SOURCE_SHA, start=START, stop=STOP, source_steps=SOURCE_STEPS,
                  seed=SEED, parts=plan[START:STOP].tolist(), total_shards=len(plan),
                  model_config=models["real"].config.to_dict(), microbatch=128,
                  normalization="independent", optimizer_state="reset both arms at source")
    return recipe, models, opts


def excluded_buyers():
    users = np.unique(np.concatenate([train.Shard("val", part).uid for part in train.parts("val")]))
    return users[users > 0]


def train_pair(shard, block, bank, probability, eligible, models, opts, steps, index, recipe, args):
    graph = CollabInput(block)
    if (probability.shape != (len(shard),) or not np.isfinite(probability).all()
            or probability.min() < 0 or probability.max() > 1):
        raise ValueError("Invalid source policy probabilities")
    result = {}
    for name in PAIR:
        bound = BoundRanker(models[name], graph, name == "zero")
        result[name] = train.learn_shard(bound, opts[name], steps, index, recipe["total_shards"],
                                         shard, block, bank, probability, eligible, args)
    if result["zero"][:2] != result["real"][:2]:
        raise RuntimeError("The arms processed a different number of steps or visits")
    next_steps, visits, _ = result["real"]
    record = dict(index=index+1, part=int(shard.part), steps=next_steps, visits=visits,
                  candidates=int(shard.size[eligible].sum()), anonymous=int((shard.uid[eligible] == 0).sum()),
                  shard_feeds_not_used=int(len(shard)-len(eligible)), loss={n: result[n][2] for n in PAIR})
    return record


def checkpoint(path, recipe, records, models, opts):
    temp = path.with_suffix(".partial")
    torch.save(dict(recipe=recipe, records=records, models={n: m.state_dict() for n,m in models.items()},
                    opts={n: [o.state_dict() for o in ls] for n,ls in opts.items()}), temp)
    os.replace(temp, path)


def restore(path, recipe, models, opts):
    if not path.exists():
        return []
    d = torch.load(path, map_location="cpu", weights_only=True)
    records = d["records"]
    if d["recipe"] != recipe or [r["part"] for r in records] != recipe["parts"][:len(records)]:
        raise ValueError("Incompatible paired checkpoint")
    steps = SOURCE_STEPS
    for j, r in enumerate(records, START+1):
        steps += (r["visits"]+train.EFFECTIVE_BATCH-1)//train.EFFECTIVE_BATCH
        if r["index"] != j or r["steps"] != steps:
            raise ValueError("Invalid paired checkpoint cursor")
    for name in PAIR:
        models[name].load_state_dict(d["models"][name], strict=True)
        for opt, saved in zip(opts[name], d["opts"][name], strict=True):
            opt.load_state_dict(saved)
    return records


def dataset_receipt(recipe):
    excluded = excluded_buyers()
    rows = []
    for part in recipe["parts"]:
        shard = train.Shard("train", part)
        ok = ~np.isin(shard.uid, excluded)
        rows.append(dict(part=part, feeds=int(ok.sum()), candidates=int(shard.size[ok].sum()),
                         excluded=int((~ok).sum()), anonymous=int((shard.uid[ok] == 0).sum())))
    return dict(parts=rows, source_sha=SOURCE_SHA, source_steps=SOURCE_STEPS,
                excluded_known_val_buyers=len(excluded), feeds=sum(r["feeds"] for r in rows),
                candidates=sum(r["candidates"] for r in rows), anonymous=sum(r["anonymous"] for r in rows),
                excluded=sum(r["excluded"] for r in rows), additional_steps=sum((r["feeds"]+127)//128 for r in rows))


@torch.inference_mode()
def forecast_shard(models, args, split, part, bank, rng):
    shard, block, lut = train.prepare(split, part, bank, args.device)
    graph = CollabInput(block)
    scores = {n: np.full(len(shard.iid),np.nan,dtype="f4") for n in models}
    for ids in train.batches(shard,np.arange(len(shard)),args.microbatch,rng,False):
        batch = train.convert(block,ids,lut)
        rows = batch.candidate_row[batch.candidate_mask].cpu().numpy()
        for name, model in models.items():
            x = graph.augment(batch,control=name == "zero")
            dense = model.dense_features(x)
            with torch.autocast(args.device,dtype=torch.bfloat16):
                value = model(x,dense)
            scores[name][rows] = value[x.candidate_mask].float().cpu().numpy()
    if any(not np.isfinite(raw).all() for raw in scores.values()):
        raise ValueError(f"Incomplete forecasts in {split}-{part}")
    return {name:pl.DataFrame(dict(feed_id=np.repeat(shard.feed,shard.size),item_id=shard.iid,score=raw))
            for name,raw in scores.items()}


@torch.inference_mode()
def forecast(models, args, split="val", output=WORK):
    keys, _ = seed_pool.canonical(split)
    bank = train.get_bank(split, args.bank_mode, args.device)
    rng = np.random.default_rng(99)
    frames = {n: [] for n in models}
    for model in models.values():
        model.eval()
    for part in train.parts(split):
        piece = forecast_shard(models,args,split,part,bank,rng)
        for name, frame in piece.items():
            frames[name].append(frame)
    for name in models:
        seed_pool.publish(pl.concat(frames[name]).sort(ev.KEY), output/f"{name}-{split}.parquet",split,keys)


def run(args):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if args.cuda_memory_gib is not None:
        if args.device != "cuda" or args.cuda_memory_gib <= 0:
            raise ValueError("A positive CUDA memory budget requires --device cuda")
        total = torch.cuda.get_device_properties(args.device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1., args.cuda_memory_gib * 2**30 / total))
    args.seed, args.microbatch, args.normalization = SEED, 128, "independent"
    recipe, models, opts = initial("cpu" if args.roster else args.device)
    if args.roster:
        ev.write_report(HERE/"roster.json", dataset_receipt(recipe))
        return
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = WORK/"paired.pt"
        records = restore(path, recipe, models, opts)
        excluded = excluded_buyers()
        if len(records) < len(recipe["parts"]):
            bank = train.get_bank("train", args.bank_mode, args.device)
            for i in range(len(records), len(recipe["parts"])):
                part = recipe["parts"][i]
                shard, block, lut = train.prepare("train",part,bank,args.device)
                steps = records[-1]["steps"] if records else SOURCE_STEPS
                row = train_pair(shard,block,lut,exploration(shard),np.flatnonzero(~np.isin(shard.uid,excluded)),
                                 models,opts,steps,START+i,recipe,args)
                records.append(row)
                checkpoint(path,recipe,records,models,opts)
                print("pair",row,flush=True)
            del bank, block, lut
        if not all((WORK/f"{n}-val.parquet").is_file() for n in PAIR):
            forecast(models,args)
        from .evaluate_pair import measure
        result = measure(WORK/"real-val.parquet", WORK/"zero-val.parquet")
        result.update(recipe=recipe, training=records, checkpoint_sha=ev.sha(path))
        ev.write_report(HERE/"paired-results.json",result)
        print(json.dumps(result["waves"], indent=2),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    cli.add_argument("--bank-mode", choices=("mmap", "device"), default="mmap")
    cli.add_argument("--cuda-memory-gib", type=float, help="Optional per-process CUDA allocator limit in GiB")
    cli.add_argument("--roster", action="store_true", help="Check the 16-shard enrollment only")
    run(cli.parse_args())
