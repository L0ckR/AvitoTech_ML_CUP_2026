"""Train from scratch on official raw feeds, keeping only one shard on the GPU."""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from .batching import budgeted_batches as batches, split_padded
from ..sequential_transducer.batches import GPUBlock
from ..sequential_transducer.data import Shard, parts, vectors
from .history import compact_block, load_shard
from .inputs import convert, new_model

WORK = Path("/tmp/avito-retrieved-history-ranker")
PRED = WORK / "predictions"
EFFECTIVE_BATCH = 128


def prepare(split, part, bank, device):
    shard = load_shard(split, part)
    if isinstance(bank, torch.Tensor):
        return shard, GPUBlock(shard, device), bank
    block, lut = compact_block(shard, bank, device)
    return shard, block, lut


def train_loss(model, batch, aux_weight, auxiliary_scale=1.):
    dense = model.dense_features(batch)
    with torch.autocast(batch.device.type, dtype=torch.bfloat16):
        score, position_score = model(batch, dense, with_position_scores=True)
    mask = batch.candidate_mask
    click = batch.target * mask
    positive = click.sum(1, keepdim=True)
    main = -(click * score.masked_fill(~mask, -1e4).log_softmax(1)).sum(1) / positive.flatten().clamp_min(1)
    teacher = (-batch.position / 10).masked_fill(~mask, -1e4).softmax(1)
    auxiliary = -(teacher * position_score.masked_fill(~mask, -1e4).log_softmax(1)).sum(1)
    return (main + aux_weight * auxiliary_scale * batch.domain_mix[:, 0] * auxiliary).sum(), main.detach().sum()


def optimizer_batches(microbatches):
    """Keep each real feed exactly once across fixed-size gradient accumulation groups."""
    pending = []
    size = 0
    for ids in microbatches:
        cursor = 0
        while cursor < len(ids):
            take = ids[cursor:cursor + EFFECTIVE_BATCH-size]
            pending.append(take)
            size += len(take)
            cursor += len(take)
            if size == EFFECTIVE_BATCH:
                yield pending
                pending, size = [], 0
    if pending:
        yield pending


def get_bank(split, mode="mmap", device="cuda"):
    start = time.monotonic()
    bank = vectors(split)
    if mode == "device":
        if torch.device(device).type != "cuda":
            raise ValueError("GPU residency requires a CUDA device")
        free, _ = torch.cuda.mem_get_info(device)
        if free < bank.nbytes + 3 * 2**30:
            print(f"Using mmap for {split}: {free/2**30:.2f} GiB free", flush=True)
            mode = "mmap"
        else:
            from ..sequential_transducer.train import load_bank
            begin = time.monotonic()
            resident = load_bank(split, device)
            torch.cuda.synchronize(device)
            print(f"Resident {split} vector table, {resident.numel()/2**30:.2f} GiB, {time.monotonic()-begin:.2f}s", flush=True)
            return resident
    if mode == "copy":
        bank = bank.copy()
    print("bank", split, mode, round(bank.nbytes / 2**30, 2), "GiB", round(time.monotonic()-start, 1), "s", flush=True)
    return bank


def restore_weights(model, name, step, device):
    state = torch.load(WORK / name / f"{step}.pt", map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    return state


@torch.inference_mode()
def predict(model, split, bank, name, step, args, converter_for=None):
    model.eval()
    frames = []
    rng = np.random.default_rng(99)
    for k in parts(split):
        s, block, lut = prepare(split, k, bank, args.device)
        make_batch = convert if converter_for is None else converter_for(s)
        scores = np.full(len(s.iid), np.nan, dtype="f4")
        for ids in batches(s, np.arange(len(s)), args.microbatch, rng, False):
            batch = make_batch(block, ids, lut)
            dense = model.dense_features(batch)
            with torch.autocast(args.device, dtype=torch.bfloat16):
                value = model(batch, dense)
            scores[np.concatenate([np.arange(s.offset[j], s.offset[j+1]) for j in ids])] = value[
                batch.candidate_mask].float().cpu().numpy()
        assert np.isfinite(scores).all()
        frames.append(pl.DataFrame(dict(feed_id=np.repeat(s.feed,s.size), item_id=s.iid, score=scores)))
    table = pl.concat(frames)
    assert len(table) == {"val":1389971, "test":2904806}[split] and not table.select("feed_id","item_id").is_duplicated().any()
    PRED.mkdir(exist_ok=True)
    output = PRED/f"{name}-{step}-{split}.parquet"
    tmp = output.with_suffix(".partial")
    table.write_parquet(tmp)
    os.replace(tmp, output)
    print("predicted", split, len(table), step, flush=True)


@torch.no_grad()
def moments(model, shard, block, lut, eligible, args, sample_size=512):
    rng = np.random.default_rng(9041)
    chosen = rng.choice(eligible, min(sample_size, len(eligible)), replace=False)
    sums = torch.zeros(model.config.n_dense, device=args.device, dtype=torch.float64)
    squares = torch.zeros_like(sums)
    count = 0
    for ids in batches(shard, chosen, args.microbatch, rng, False):
        b = convert(block, ids, lut)
        x = model.dense_features(b)[b.candidate_mask].float()
        sums += x.sum(0, dtype=torch.float64)
        squares += x.square().sum(0, dtype=torch.float64)
        count += len(x)
    return sums, squares, count


def apply_statistics(model, sums, squares, count):
    mean = sums / count
    model.dense_mean.copy_(mean)
    model.dense_std.copy_((squares / count - mean.square()).clamp_min(1e-6).sqrt())
    assert torch.isfinite(model.dense_std).all()


def order(args):
    # Spread the first milestones across all parts, including the three source time periods.
    pool = np.random.default_rng(51762).permutation(parts("train"))[:args.parts]
    first_seed = getattr(args,"order_seed",None)
    first_seed = args.seed if first_seed is None else first_seed
    return np.concatenate([np.random.default_rng(first_seed+e).permutation(pool) for e in range(args.epochs)])


def update(model, opts, visits, steps, fraction, warmup, peak_lr=.002):
    cooldown = max(0., min(1., (fraction - .8)/.2))
    factor = min(1., (steps + 1) / warmup) * (1 - .97 * math.sqrt(cooldown))
    for p in model.parameters():
        if p.grad is not None:
            p.grad.mul_(1 / visits)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    for opt in opts:
        for pg in opt.param_groups:
            pg["lr"] = peak_lr * factor
        opt.step()
        opt.zero_grad(set_to_none=True)
    return norm


def learn_shard(model, opts, steps, j, total_shards, shard, block, lut, probability, eligible, args,
                *, position_factors=None, gradient_norms=None, physical_budget=None, decay_interval=None,
                groups_per_update=1):
    rng = np.random.default_rng(1579*args.seed+j)
    torch.manual_seed(args.seed*777+j)
    model.train()
    consumed = 0
    pending_groups, pending_denom = 0, 0
    loss_sum = torch.zeros((),device=args.device)
    for group in optimizer_batches(batches(shard, eligible, args.microbatch, rng, True)):
        size = sum(map(len, group))
        denom = EFFECTIVE_BATCH if args.normalization == "independent" else size
        prod_mass = float((1. - probability[np.concatenate(group)]).sum())
        extra = denom / max(prod_mass, 1e-6) if args.normalization == "independent" else 1.
        pieces = group
        if physical_budget is not None:
            pieces = (sub for planned in group for sub in split_padded(shard.size, planned, *physical_budget))
        for take in pieces:
            b = convert(block, take, lut, probability)
            fraction = (j+consumed/len(eligible))/total_shards
            aux_weight = .5-.4*np.sqrt(np.clip((fraction-.8)/.2,0,1))
            scale = extra
            if position_factors is not None:
                scale = extra * torch.as_tensor(position_factors[take], device=b.device, dtype=torch.float32)
            loss, main_loss = train_loss(model,b,aux_weight,scale)
            loss.backward()
            loss_sum += main_loss
            consumed += len(take)
        pending_groups += 1
        pending_denom += denom
        if pending_groups < groups_per_update and consumed < len(eligible):
            continue
        if decay_interval is not None:
            start, end = decay_interval
            fraction = .8 + .2 * ((j + consumed/len(eligible)) - start) / (end - start)
        norm = update(model,opts,pending_denom,steps,fraction,min(500,max(20,total_shards*4)),getattr(args,"peak_lr",.002))
        pending_groups, pending_denom = 0, 0
        if gradient_norms is not None:
            gradient_norms.append(norm.detach())
        steps += 1
    assert consumed == len(eligible)
    mean_loss = loss_sum.item() / consumed
    assert np.isfinite(mean_loss)
    return steps, consumed, mean_loss


class Member:
    """One independently initialized ranker, its optimizer and its recoverable shard boundary."""
    def __init__(self, args, plan):
        from .muon import make_optimizers
        self.args = args
        self.job = WORK / args.name
        self.job.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(args.seed)
        self.model = new_model().to(args.device)
        self.opts = make_optimizers(self.model)
        objective = "click+order" if args.normalization == "joint" else "click+order/independent"
        self.config = dict(seed=args.seed, parts=args.parts, epochs=args.epochs, microbatch=args.microbatch,
                           objective=objective, plan=plan.tolist())
        self.index = self.steps = self.feeds = 0
        self.records = []
        resume = self.job / "resume.pt"
        if resume.exists():
            state = torch.load(resume,map_location=args.device,weights_only=False)
            if self.config != state["config"]:
                raise ValueError(f"Checkpoint configuration differs for {args.name}")
            self.model.load_state_dict(state["model"])
            for opt, saved in zip(self.opts,state["opts"],strict=True):
                opt.load_state_dict(saved)
            self.index, self.steps, self.feeds, self.records = [state[k] for k in ("index","steps","feeds","records")]
            if self.index != len(self.records) or self.feeds != sum(r["visits"] for r in self.records):
                raise ValueError(f"Invalid checkpoint counters for {args.name}")

    def save(self, row, last):
        self.records.append(row)
        self.index = row["index"]
        self.feeds += row["visits"]
        state = dict(index=self.index,steps=self.steps,feeds=self.feeds,records=self.records,
                     model=self.model.state_dict(),opts=[o.state_dict() for o in self.opts],config=self.config)
        # Publish a milestone before the resume pointer. An interrupted write can replay this shard.
        if self.index in self.args.save or self.index == last:
            partial = self.job / f"{self.index}.partial"
            torch.save(dict(model=state["model"],config=self.config,index=self.index),partial)
            os.replace(partial,self.job/f"{self.index}.pt")
        temp = self.job / "resume.partial"
        torch.save(state,temp)
        os.replace(temp,self.job/"resume.pt")
        progress = dict(index=self.index,steps=self.steps,visits=self.feeds,records=self.records)
        temp = self.job / "progress.partial"
        temp.write_text(json.dumps(progress,indent=2))
        os.replace(temp,self.job/"progress.json")


def initialize_statistics(members, plan, shard, block, lut, bank, eligible, excluded):
    cold = [m for m in members if not m.index]
    if not cold:
        return
    trained = next((m for m in members if m.index),None)
    first = cold[0]
    args = first.args
    if trained is None:
        sums, squares, count = moments(first.model,shard,block,lut,eligible,args)
        if args.normalization == "independent":
            for part in plan[1:min(8,args.parts)]:
                other, other_block, other_lut = prepare("train",int(part),bank,args.device)
                permitted = np.flatnonzero(~np.isin(other.uid,excluded))
                a, b, c = moments(first.model,other,other_block,other_lut,permitted,args)
                sums += a
                squares += b
                count += c
                del other_block,other_lut,other
        apply_statistics(first.model,sums,squares,count)
        trained = first
    # Raw dense statistics are data-only and use the same seed-independent early sample.
    for member in cold:
        member.model.dense_mean.copy_(trained.model.dense_mean)
        member.model.dense_std.copy_(trained.model.dense_std)


def train_members(configs):
    from contextlib import ExitStack
    import fcntl
    from .domain import exploration
    args = configs[0]
    plan = order(args)
    if len({c.name for c in configs}) != len(configs) or len({c.seed for c in configs}) != len(configs):
        raise ValueError("Independent seeds need separate checkpoints and different initializations")
    for c in configs[1:]:
        if (c.device, c.microbatch, c.normalization, c.stop) != (args.device,args.microbatch,args.normalization,args.stop) or not np.array_equal(order(c),plan):
            raise ValueError("Sharing a shard requires equal data order, batch budget and objective")
    with ExitStack() as stack:
        for c in sorted(configs,key=lambda x:x.name):
            job = WORK/c.name
            job.mkdir(parents=True,exist_ok=True)
            lock = stack.enter_context((job/"training.lock").open("a"))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        members = [Member(c,plan) for c in configs]
        excluded = np.unique(np.concatenate([Shard("val",k).uid for k in parts("val")]))
        excluded = excluded[excluded > 0]
        first = min(m.index for m in members)
        end = min(args.stop,len(plan))
        if first >= end:
            return
        bank = get_bank("train",args.bank_mode,args.device)
        validation_bank = None
        print("source", [(m.args.name,m.index) for m in members], "target", end, flush=True)
        for j in range(first,end):
            start = time.monotonic()
            shard, block, lut = prepare("train",int(plan[j]),bank,args.device)
            probability = exploration(shard)
            eligible = np.flatnonzero(~np.isin(shard.uid,excluded))
            if probability.shape != (len(shard),) or not np.isfinite(probability).all() or probability.min()<0 or probability.max()>1:
                raise ValueError(f"Invalid policy probabilities for shard {int(plan[j])}")
            if j == 0:
                initialize_statistics(members,plan,shard,block,lut,bank,eligible,excluded)
            prepare_seconds = time.monotonic()-start
            for member in members:
                if member.index > j:
                    continue
                assert member.index == j
                train_start = time.monotonic()
                member.steps, count, loss = learn_shard(member.model,member.opts,member.steps,j,len(plan),
                                                        shard,block,lut,probability,eligible,member.args)
                train_seconds = time.monotonic()-train_start
                row = dict(index=j+1,part=int(plan[j]),visits=count,rows=int(shard.size[eligible].sum()),
                           loss=loss,random_mass=float(probability[eligible].mean()),
                           seconds=prepare_seconds+train_seconds,prepare_seconds=prepare_seconds,
                           train_seconds=train_seconds,global_gpu_bank=isinstance(bank,torch.Tensor))
                member.save(row,len(plan))
                print(member.args.name,row,flush=True)
                if member.index in member.args.validate:
                    if validation_bank is None:
                        validation_bank = get_bank("val",args.bank_mode,args.device)
                    predict(member.model,"val",validation_bank,member.args.name,member.index,member.args)


def run(args):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if args.predict:
        torch.manual_seed(args.seed)
        model = new_model().to(args.device)
        restore_weights(model,args.name,args.step,args.device)
        predict(model,args.predict,get_bank(args.predict,args.bank_mode,args.device),args.name,args.step,args)
        return
    configs = [args]
    if args.second_seed is not None:
        if not args.second_name or args.order_seed is None:
            raise ValueError("Provide --second-name and a common --order-seed for paired training")
        configs.append(argparse.Namespace(**{**vars(args),"seed":args.second_seed,"name":args.second_name}))
    train_members(configs)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",default="retr16-muon42")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--order-seed",type=int,help="Use the same train shard order across initializations")
    p.add_argument("--second-seed",type=int)
    p.add_argument("--second-name")
    p.add_argument("--parts",type=int,default=64)
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--stop",type=int,default=1024)
    p.add_argument("--save",nargs="+",type=int,default=[4,16,64,128])
    p.add_argument("--validate",nargs="*",type=int,default=[])
    p.add_argument("--microbatch",type=int,default=24)
    p.add_argument("--normalization",choices=("joint","independent"),default="joint")
    p.add_argument("--device",default="cuda",choices=("cuda","cpu"))
    p.add_argument("--bank-mode",default="mmap",choices=("mmap","copy","device"))
    p.add_argument("--predict",choices=("val","test"))
    p.add_argument("--step",type=int,default=16)
    run(p.parse_args())
