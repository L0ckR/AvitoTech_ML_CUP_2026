"""Estimate a training-only display offset on other buyers and compare two identical source rankers."""
import argparse
import copy
import fcntl
import hashlib
import json
from pathlib import Path

import numba as nb
import numpy as np
import polars as pl
import torch
from torch import nn
from avito_ranker.data import flatten

from neural_prepare import write_json
from ..aligned_history.compare import compare_files
from ..item_response.build import POSITION, FROM_END, SIZE
from . import sequence
from .blocks import NAMES, ROOT, Source, domain, order
from .cross_ranker import Block, Ranker, RAW, log_prob, segment_sum


ARMS = ("ordinary", "position_adjusted")
SEED = 62071
CELL_SHAPE = (len(POSITION)+1, len(FROM_END)+1, len(SIZE)+1)
HERE = Path(__file__).resolve().parent


def fold(users, feeds):
    return (np.where(users > 0, users.astype("i8"), -1-feeds.astype("i8")) % 2).astype("i4")


def positions(p, sizes):
    start = np.r_[0, np.cumsum(sizes)[:-1]]
    remaining = np.repeat(np.maximum.reduceat(p, start), sizes)-p
    a = np.searchsorted(POSITION, p, side="right")
    e = np.searchsorted(FROM_END, remaining, side="right")
    n = np.repeat(np.searchsorted(SIZE, sizes, side="right"), sizes)
    return np.ravel_multi_index((a,e,n), CELL_SHAPE)


def calibrate(src, panel, excluded):
    bins = int(np.prod(CELL_SHAPE))
    observed, expected = (np.zeros((2,bins),"f8") for _ in range(2))
    checks = []
    count = rows_seen = 0
    for part in panel:
        fr, cr, _ = src.ranges(part)
        m = src.n[fr]
        start = src.coff[fr]-cr.start
        users, feeds = (src.feeds[k].to_numpy()[fr] for k in ("user_id","feed_id"))
        with np.load(src.cache(int(part)),allow_pickle=False) as stored:
            probability = stored["exploration"]
        weight = probability.astype("f8")**2
        weight[np.isin(users, excluded)] = 0.
        cell = positions(src.values("cand_pos",cr), m)
        y = src.values("cand_target",cr).astype("f8")
        k = np.add.reduceat(y,start)
        if np.any(k < 1):
            raise ValueError("Empty target in calibration source")
        f = np.repeat(fold(users,feeds),m)
        w = np.repeat(weight/k,m)*y
        observed += np.bincount(f*bins+cell,weights=w,minlength=2*bins).reshape(2,bins)
        expected += np.bincount(f*bins+cell,weights=np.repeat(weight/m,m),minlength=2*bins).reshape(2,bins)
        checks.append((cell, f, start, m, y, k, weight))
        count += int((weight>0).sum())
        rows_seen += int(m[weight>0].sum())
    coarse_obs = observed.reshape(2,*CELL_SHAPE).sum(-1,keepdims=True)
    coarse_exp = expected.reshape(2,*CELL_SHAPE).sum(-1,keepdims=True)
    coarse_ratio = (coarse_obs+2.)/(coarse_exp+2.)
    ratio = (observed.reshape(2,*CELL_SHAPE) + 6.*coarse_ratio)/(expected.reshape(2,*CELL_SHAPE)+6.)
    table = np.log(ratio).clip(-4,4).reshape(2,bins).astype("f4")
    control = adjusted = mass = 0.
    for cell, f, start, m, y, k, weight in checks:
        b = table[1-f,cell].astype("f8")
        logprob = b-np.repeat(np.log(np.add.reduceat(np.exp(b),start)),m)
        control += weight @ np.log(m)
        adjusted -= weight @ (np.add.reduceat(y*logprob,start)/k)
        mass += weight.sum()
    if not (mass > 0 and np.isfinite(table).all()):
        raise ValueError("No exploratory support for the position model")
    receipt = dict(blocks=panel.tolist(), positive_weight_feeds=count, positive_weight_rows=rows_seen,
                   effective_feed_weight=float(mass), ordinary_nll=float(control/mass),
                   opposite_buyer_offset_nll=float(adjusted/mass), cells=CELL_SHAPE,
                   table_sha=hashlib.sha256(table.tobytes()).hexdigest())
    return table, receipt


class SequenceBlock(Block):
    def __init__(self, src, idx):
        super().__init__(src, idx)
        values = np.load(sequence.OUT/src.split/f"{idx:04d}.npy",allow_pickle=False)
        if values.shape != (len(self.item_id), 3):
            raise ValueError("Sequence scores have the wrong candidate coordinates")
        self.seq = torch.from_numpy(np.log1p(values))

    def inputs(self, ids):
        inputs, rows, groups = self.batch(ids)
        return (*inputs, self.seq[rows]), rows, groups


class Network(Ranker):
    def __init__(self, center, scale):
        super().__init__("residual",center,scale)
        self.covisits = nn.Sequential(nn.Linear(6,16),nn.SiLU(),nn.Linear(16,2))
        self.interact = [NAMES.index(name) for name in ("cos_user","max_history","log_size")]

    def forward(self, features, category, item, user, history, group, seq):
        scores = super().forward(features,category,item,user,history,group)
        return scores + self.covisits(torch.cat((seq, features[:,self.interact]), dim=1))


def update(models, optimizers, block, ids, table, seed):
    group_fold = fold(block.user_id, block.feed_id)
    cell = positions(block.pos.numpy(), block.sizes)
    bias = torch.from_numpy(table[np.repeat(1-group_fold, block.sizes), cell])
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    losses = np.zeros(2)
    for lo in range(0,len(ids),96):
        batch = ids[lo:lo+96]
        features, r, g = block.inputs(batch)
        n = len(batch)
        y = block.y[r]
        target = y/segment_sum(y,g,n).clamp_min(1)[g]
        soft_position = log_prob(-block.pos[r]/10.,g,n).exp()
        aux_weight = .5*(1.-block.exploration[batch])
        for j, (model, optimizer) in enumerate(zip(models,optimizers,strict=True)):
            scores = model(*features)
            relevance = scores[:,0] + bias[r] if j==1 else scores[:,0]
            primary = -segment_sum(target*log_prob(relevance,g,n),g,n)
            aux = -segment_sum(soft_position*log_prob(scores[:,1],g,n),g,n)
            loss = (primary+aux_weight*aux).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
            optimizer.step()
            losses[j] += primary.detach().sum().item()
    return (losses/len(ids)).tolist()


@torch.inference_mode()
def predict(models, run, step, split):
    source = Source(split)
    frames = [[] for _ in models]
    for idx in order(len(source.n),split):
        b = SequenceBlock(source,idx)
        values = [np.full(len(b.item_id),np.nan,"f4") for _ in models]
        for lo in range(0,len(b.sizes),96):
            ids = np.arange(lo,min(lo+96,len(b.sizes)))
            inputs, rows, _ = b.inputs(ids)
            for model, s in zip(models,values,strict=True):
                s[rows.numpy()] = model(*inputs)[:,0].numpy()
        frame = pl.DataFrame({"feed_id": np.repeat(b.feed_id,b.sizes), "item_id":b.item_id})
        for parts,s in zip(frames,values,strict=True):
            if not np.isfinite(s).all():
                raise ValueError("Incomplete forecast")
            parts.append(frame.with_columns(pl.Series("score",s)))
    paths = {}
    for name, parts in zip(ARMS,frames,strict=True):
        dst = run/f"{name}-{step}-{split}.parquet"
        tmp = dst.with_suffix(".partial")
        pl.concat(parts).write_parquet(tmp)
        tmp.replace(dst)
        paths[name] = dst
    return paths


def save(path, state):
    tmp = path.with_suffix(".partial")
    torch.save(state,tmp)
    tmp.replace(path)


def train(args):
    src = Source("train")
    domain.CACHE = ROOT/"policy"
    excluded = np.unique(np.concatenate([flatten.read_feeds(s)["user_id"].to_numpy() for s in ("val","test")]))
    excluded = excluded[excluded>0]
    panel = order(len(src.n),"train")[:args.panel]
    # A separate set of chronological blocks estimates logging effects. Buyer folds further separate nuisance labels.
    nuisance, plan = panel[32:64], np.r_[panel[:32],panel[64:]]
    table, receipt = calibrate(src,nuisance,excluded)
    write_json(args.run/"position-offset.json",receipt)
    print("nuisance",receipt,flush=True)
    first = SequenceBlock(src,plan[0])
    eligible = np.repeat(~np.isin(first.user_id,excluded),first.sizes)
    sample = first.features.numpy()[np.flatnonzero(eligible)[::7]].astype("f8")
    center, scale = sample.mean(0).astype("f4"),sample.std(0).clip(.03).astype("f4")
    del first
    models, optimizers, averages = [], [], []
    for _ in ARMS:
        torch.manual_seed(SEED)
        model = Network(center,scale)
        models.append(model)
        averages.append(copy.deepcopy(model).requires_grad_(False))
        optimizers.append(torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02))
    config = dict(plan=plan.tolist(), seed=SEED, calibration=receipt, table_sha=receipt["table_sha"],
                  code_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  donor_sha=src.donors.signature, excluded_users=len(excluded), numeric=list(NAMES),
                  input_sha=hashlib.sha256(Path(__file__).with_name("blocks.py").read_bytes()).hexdigest(),
                  parameters=sum(p.numel() for p in models[0].parameters()), feed_batch=96, ema_decay=.90)
    recipe = hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    records = []
    checkpoint = args.run/"resume.pt"
    if checkpoint.exists():
        stored = torch.load(checkpoint,map_location="cpu",weights_only=True)
        if recipe != stored["recipe"]:
            raise ValueError("Cannot resume a different likelihood experiment")
        for key, objects in (("models",models),("averages",averages),("optimizers",optimizers)):
            for obj, state in zip(objects,stored[key],strict=True):
                obj.load_state_dict(state)
        records = stored["records"]
    def report(step):
        paths = predict(averages,args.run,step,"val")
        waves = compare_files(RAW,paths)
        out = dict(step=step,config=config,train_feeds=sum(r["feeds"] for r in records),
                   train_rows=sum(r["rows"] for r in records),waves=waves)
        write_json(HERE/f"position-{step}.json",out)
        write_json(args.run/f"comparison-{step}.json",out)
        print("validation",step,{w:r["ndcg"] for w,r in waves.items()},flush=True)
    if records and len(records) in args.milestones and not (args.run/f"comparison-{len(records)}.json").exists():
        report(len(records))
    for step, idx in enumerate(plan[len(records):],len(records)+1):
        if not (sequence.OUT/"train"/f"{idx:04d}.npy").exists():
            with (sequence.OUT/"train.lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                sequence.run("train",args.panel)
        b = SequenceBlock(src,idx)
        ids = np.flatnonzero(~np.isin(b.user_id,excluded))
        loss = update(models,optimizers,b,ids,table,SEED+step)
        with torch.no_grad():
            share = 1./min(step,10)
            for avg, model in zip(averages,models,strict=True):
                for older, newer in zip(avg.parameters(),model.parameters(),strict=True):
                    older.lerp_(newer,share)
        row = dict(step=step,block=int(idx),feeds=len(ids),rows=int(b.sizes[ids].sum()),loss=loss)
        records.append(row)
        snapshot = dict(recipe=recipe,records=records,models=[m.state_dict() for m in models],
                        averages=[m.state_dict() for m in averages],optimizers=[o.state_dict() for o in optimizers])
        save(checkpoint,snapshot)
        write_json(args.run/"progress.json",dict(step=step,latest=row))
        if step in args.milestones:
            save(args.run/f"paired-{step}.pt",snapshot)
            report(step)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=ROOT.parent/"position-likelihood")
    p.add_argument("--panel",type=int,default=256)
    p.add_argument("--milestones",type=int,nargs="+",default=[32,128,224])
    p.add_argument("--threads",type=int,default=2)
    args = p.parse_args()
    if args.panel < 64:
        p.error("Use at least 64 blocks, including 32 distinct logging calibration blocks")
    torch.set_num_threads(args.threads)
    nb.set_num_threads(args.threads)
    args.run.mkdir(parents=True,exist_ok=True)
    with (args.run/"training.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train(args)
