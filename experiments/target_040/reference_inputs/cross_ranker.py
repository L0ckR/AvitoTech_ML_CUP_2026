"""Compare low-rank feature crosses with matched residual layers on identical source feeds."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import numba as nb
import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

from avito_ranker.data import flatten
from evaluate import write_submission
from neural_prepare import write_json
from .. import validation
from ..aligned_history.compare import compare_files
from .blocks import NAMES, ROOT, Source, domain, order


ARMS = ("residual", "cross")
SEED = 73591
RAW = Path(".cache/target040/raw/competition")
RUN = ROOT.parent / "cross-ranker"
RESULTS = Path(__file__).resolve().parent


class Ranker(nn.Module):
    def __init__(self, arm, center, scale):
        super().__init__()
        self.cross = arm == "cross"
        self.register_buffer("center", torch.as_tensor(center))
        self.register_buffer("scale", torch.as_tensor(scale))
        self.item = nn.Linear(128, 12, bias=False)
        self.category = nn.Embedding(54, 8)
        width = len(NAMES) + 3 * 12 + 8
        self.layers = nn.ModuleList(nn.Sequential(nn.Linear(width, 16, bias=False),
                                                 nn.Linear(16, width)) for _ in range(2))
        self.output = nn.Sequential(nn.Linear(width, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 2))
        self.skip = nn.Linear(len(NAMES), 2, bias=False)

    def forward(self, features, category, item, user, history, group):
        numeric = ((features - self.center) / self.scale).clamp(-6, 6)
        candidate = self.item(item)
        x0 = torch.cat((numeric, self.category(category), candidate,
                        candidate * self.item(user)[group],
                        candidate * self.item(history)[group]), dim=-1)
        x = x0
        for layer in self.layers:
            projected = layer(x)
            x = x + (x0 * projected if self.cross else F.gelu(projected))
        return self.skip(numeric) + self.output(x)


def unit_vectors(values):
    tensor = torch.from_numpy(np.array(values, dtype="f4", copy=True))
    return F.normalize(tensor, dim=1) * np.sqrt(128.)


class Block:
    def __init__(self, src, idx):
        fr, cr, _ = src.ranges(idx)
        with np.load(src.cache(int(idx)), allow_pickle=False) as archive:
            self.features = torch.from_numpy(archive["features"].astype("f4"))
            self.exploration = torch.from_numpy(archive["exploration"].astype("f4"))
            self.history = unit_vectors(archive["history"])
        self.sizes = src.n[fr]
        self.offsets = src.coff[fr] - cr.start
        self.user_id = src.feeds["user_id"].to_numpy()[fr]
        self.feed_id = src.feeds["feed_id"].to_numpy()[fr]
        self.item_id = src.values("cand_item_id", cr)
        self.user = unit_vectors(src.values("user_emb", fr))
        indices = src.values("cand_emb_idx", cr)
        self.item = unit_vectors(src.bank[np.maximum(indices, 0)])
        self.item[torch.from_numpy(indices < 0)] = 0
        self.category = torch.from_numpy(src.values("cand_category_id", cr).astype("i8"))
        if src.split == "train":
            self.y = torch.from_numpy(src.values("cand_target", cr).astype("f4"))
            self.pos = torch.from_numpy(src.values("cand_pos", cr).astype("f4"))

    def batch(self, ids):
        lengths = self.sizes[ids]
        rows = flatten.rows_of_feeds(self.offsets[ids], lengths)
        groups = torch.from_numpy(np.repeat(np.arange(len(ids)), lengths))
        r = torch.from_numpy(rows)
        inputs = (self.features[r], self.category[r], self.item[r], self.user[ids], self.history[ids], groups)
        return inputs, r, groups


def segment_sum(values, groups, count):
    return values.new_zeros(count).index_add_(0, groups, values)


def log_prob(values, groups, count):
    maxima = values.new_full((count,), float("-inf")).scatter_reduce_(0, groups, values.detach(), reduce="amax")
    shifted = values - maxima[groups]
    return shifted - torch.log(segment_sum(shifted.exp(), groups, count))[groups]


def learn(models, optimizers, block, ids, batch_size, rng):
    totals = np.zeros(len(models))
    rows_seen = 0
    rng.shuffle(ids)
    for lo in range(0, len(ids), batch_size):
        batch = ids[lo:lo+batch_size]
        features, r, g = block.batch(batch)
        n = len(batch)
        y = block.y[r]
        target = y / segment_sum(y, g, n).clamp_min(1)[g]
        p = block.exploration[batch]
        pos_distribution = log_prob(-block.pos[r] / 10., g, n).exp()
        for j, (model, optimizer) in enumerate(zip(models, optimizers, strict=True)):
            scores = model(*features)
            click = -segment_sum(target * log_prob(scores[:, 0], g, n), g, n)
            position = -segment_sum(pos_distribution * log_prob(scores[:, 1], g, n), g, n)
            loss = (click + .5 * (1. - p) * position).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
            optimizer.step()
            totals[j] += click.detach().sum().item()
        rows_seen += len(r)
    return rows_seen, (totals / len(ids)).tolist()


@torch.inference_mode()
def forecast(models, split, run, step):
    source = Source(split)
    frames = [[] for _ in models]
    for idx in order(len(source.n), split):
        block = Block(source, idx)
        values = [np.full(len(block.item_id), np.nan, "f4") for _ in models]
        for lo in range(0, len(block.sizes), 96):
            ids = np.arange(lo, min(lo+96, len(block.sizes)))
            features, rows, _ = block.batch(ids)
            for scores, model in zip(values, models, strict=True):
                scores[rows.numpy()] = model(*features)[:, 0].numpy()
        table = pl.DataFrame(dict(feed_id=np.repeat(block.feed_id, block.sizes), item_id=block.item_id))
        for parts, scores in zip(frames, values, strict=True):
            if not np.isfinite(scores).all():
                raise ValueError("Incomplete cross-ranker forecast")
            parts.append(table.with_columns(pl.Series("score", scores)))
    paths = {}
    for arm, parts in zip(ARMS, frames, strict=True):
        dst = run / f"{arm}-{step}-{split}.parquet"
        path = dst.with_suffix(".partial")
        table = pl.concat(parts)
        if split == "test":
            write_submission(table, RAW/"sample_submission.parquet", path)
        else:
            table.write_parquet(path)
        path.replace(dst)
        paths[arm] = dst
    return paths


def report(models, args, step, records, config):
    paths = forecast(models, "val", args.run, step)
    comparisons = compare_files(RAW, paths)
    hashes = {}
    for arm, path in paths.items():
        with path.open("rb") as stream:
            hashes[arm] = hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(step=step, training=config, train_feeds=sum(x["feeds"] for x in records),
                  train_rows=sum(x["rows"] for x in records), waves=comparisons, sha256=hashes)
    write_json(args.run / f"comparison-{step}.json", report)
    write_json(args.result_dir / f"cross-{step}.json", report)
    print("validation", step, {k:v["ndcg"] for k,v in comparisons.items()}, flush=True)


def train(args):
    domain.CACHE = ROOT / "policy"
    train_data = Source("train")
    excluded = np.unique(np.concatenate([flatten.read_feeds(s)["user_id"].to_numpy() for s in ("val","test")]))
    excluded = excluded[excluded > 0]
    plan = order(len(train_data.n), "train")[:args.blocks]
    schedule = np.concatenate([plan if ep == 0 else np.random.default_rng(SEED+ep).permutation(plan)
                               for ep in range(args.epochs)])
    config = dict(seed=SEED, blocks=plan.tolist(), epochs=args.epochs, feed_batch=args.feed_batch,
                  numeric=list(NAMES), donor_sha=train_data.donors.signature, policy_sha=domain.calibration()[1],
                  excluded_sha=hashlib.sha256(excluded.tobytes()).hexdigest(), width=64, rank=16,
                  position_weight=.5, lr=.001, clip=3, code_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    recipe = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    checkpoint = args.run / "resume.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True) if checkpoint.exists() else None
    if saved is not None and saved["recipe"] != recipe:
        raise ValueError("Resume configuration differs")
    if saved is None:
        first = Block(train_data, plan[0])
        eligible = np.repeat(~np.isin(first.user_id, excluded), first.sizes)
        fit = first.features.numpy()[np.flatnonzero(eligible)[::7]].astype("f8")
        center, scale = fit.mean(0).astype("f4"), np.maximum(fit.std(0), .03).astype("f4")
        del first
    else:
        center, scale = [saved["models"][0][key].numpy() for key in ("center", "scale")]
    models, optimizers = [], []
    for j, arm in enumerate(ARMS):
        torch.manual_seed(SEED)
        model = Ranker(arm, center, scale)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.02)
        if saved:
            model.load_state_dict(saved["models"][j])
            optimizer.load_state_dict(saved["optimizers"][j])
        models.append(model)
        optimizers.append(optimizer)
    config["parameters_per_arm"] = sum(p.numel() for p in models[0].parameters())
    records = saved["records"] if saved is not None else []
    if len(records) in args.milestones and not (args.run/f"comparison-{len(records)}.json").exists():
        report(models, args, len(records), records, config)
    for step, idx in enumerate(schedule[len(records):], len(records)+1):
        block = Block(train_data, idx)
        ids = np.flatnonzero(~np.isin(block.user_id, excluded))
        rows, loss = learn(models, optimizers, block, ids, args.feed_batch, np.random.default_rng(SEED+step))
        rec = dict(step=step, block=int(idx), feeds=len(ids), rows=rows, click_loss=loss)
        records.append(rec)
        tmp = checkpoint.with_suffix(".partial")
        snapshot = dict(recipe=recipe, models=[m.state_dict() for m in models],
                        optimizers=[o.state_dict() for o in optimizers], records=records)
        torch.save(snapshot, tmp)
        tmp.replace(checkpoint)
        write_json(args.run / "progress.json", dict(recipe=recipe, step=step, records=records))
        print("train", rec, flush=True)
        if step in args.milestones:
            torch.save(snapshot, args.run/f"paired-{step}.pt")
            report(models, args, step, records, config)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=RUN)
    p.add_argument("--result-dir", type=Path, default=RESULTS)
    p.add_argument("--blocks", type=int, default=32)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--feed-batch", type=int, default=64)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--milestones", type=int, nargs="+", default=[8, 32, 64])
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    nb.set_num_threads(args.threads)
    args.run.mkdir(parents=True, exist_ok=True)
    args.result_dir.mkdir(parents=True, exist_ok=True)
    with (args.run / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args)
