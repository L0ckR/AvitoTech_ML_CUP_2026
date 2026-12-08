"""Recompute r02 on each intact list shown to its actual and two historical buyers."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
import polars as pl
import torch
from scipy.stats import rankdata

from features import _history_features, _unit_vectors
from neural_data import collate_feeds
from neural_model import HistoryRanker
from ....frozen_readout.measure import VAL, FEATURES
from ....observation_model.neural_cache import load_data, SOURCE
from ...shared_assortment.stage import half
from .stage import HERE, WORK, PERSON

CHECKPOINT = Path("/tmp/avito-fulltrain/results/train-r02/seed-42/pretrained.pt")


def embedding_bank(root):
    folder = root / "item_embeddings" if (root / "item_embeddings").is_dir() else root
    meta = json.loads((folder / "data.meta").read_text())
    return np.memmap(folder / "data.memmap", mode="r", dtype=meta["dtype"],
                     shape=tuple(meta["shape"]), order=meta.get("order", "C"))


class Snapshots:
    def __init__(self, frame, bank, original_indices=None):
        self.columns = {k: frame[k].rechunk() for k in PERSON if k.startswith("history__") or k == "user_embedding"}
        self.lookup = {v:i for i,v in enumerate(frame["feed_id"].to_list())}
        self.bank = bank
        self.original_indices = original_indices

    @lru_cache(maxsize=256)
    def get(self, feed):
        index = self.lookup[feed]
        values = {k: v[index].to_numpy() for k, v in self.columns.items()}
        if self.original_indices is not None:
            key = "history__item_id__embedding_idx"
            raw = values[key]
            remap = np.searchsorted(self.original_indices, raw)
            known = raw >= 0
            np.testing.assert_array_equal(self.original_indices[remap[known]], raw[known])
            values[key] = np.where(known,remap,-1)
        return values


def relative(values):
    return rankdata(values, method="average").astype("f4") / len(values), values - values.mean(dtype="f8")


class Replay:
    def __init__(self, data):
        self.data = data
        self.names = {name: col for col, name in enumerate(data.feature_names)}
        self.keys = data.keys["item_id"].to_numpy()

    def features(self, ix, donor, bank):
        d = self.data
        rows = slice(d.offsets[ix], d.offsets[ix+1])
        native = d[ix]
        item = native["candidate_embeddings"].numpy()
        unit = _unit_vectors(item, np.linalg.norm(item, axis=1))
        user = donor["user_embedding"].astype("f4")
        numeric = dict(embedding_dot=item @ user, embedding_cosine=unit @ _unit_vectors(user, np.linalg.norm(user)))
        fields = dict(item_id=self.keys[rows], category_id=d.category[rows].numpy(), **donor)
        numeric.update(_history_features(fields, unit, bank))
        for field in ("embedding_dot", "embedding_cosine"):
            rank, diff = relative(numeric[field])
            numeric[field + "_feed_rank"], numeric[field + "_feed_diff"] = rank, diff
        cols = [self.names[n] for n in numeric]
        sampled = torch.from_numpy(np.column_stack(list(numeric.values())).astype("f4"))
        mean, std = d.normalization
        # __getitem__ materializes a new normalized numeric array for every call.
        native["candidate_features"][:, cols] = ((sampled - mean[cols]) / std[cols]).clamp(-10, 10)
        history = donor["history__item_id__embedding_idx"][:d.history_limit]
        assert np.all((history >= -1) & (history < len(bank)))
        embeddings = np.array(bank[np.maximum(history, 0)], dtype="f4")
        embeddings[history < 0] = 0
        native["history_embeddings"] = torch.from_numpy(embeddings)
        native["user_embedding"] = torch.from_numpy(user)
        for source, target in (("category_id","category"), ("event_type","type"), ("event_source","source")):
            native["history_" + target] = torch.from_numpy(donor["history__" + source][:d.history_limit].astype("i8"))
        return native


@torch.inference_mode()
def forward(model, batch, device, packed=None):
    if packed is None:
        packed = pack(batch,device)
    logits = model(packed).cpu().numpy()
    return [v[:len(row["candidate_category"])].copy() for row, v in zip(batch, logits)]


def pack(batch, device):
    return {k:v.to(device) for k,v in collate_feeds(batch).items() if k not in {"target","position"}}


def audit(replay, own, model, device):
    rng = np.random.default_rng(34179)
    indices = rng.choice(len(replay.data), 256, replace=False)
    maximum, log_error = {}, 0.
    for start in range(0,len(indices),8):
        batch = indices[start:start+8]
        originals = [replay.data[ix] for ix in batch]
        rebuilt = [replay.features(ix, own.get(replay.data.feeds["feed_id"][int(ix)]), own.bank) for ix in batch]
        for a,b in zip(originals,rebuilt):
            for key in a:
                if a[key].numel():
                    err = (a[key] - b[key]).abs().max().item()
                    maximum[key] = max(maximum.get(key, 0.), err)
        old, new = forward(model, originals, device), forward(model, rebuilt, device)
        log_error = max(log_error,max(float(np.max(np.abs(a-b))) for a,b in zip(old,new)))
    result = dict(feeds=len(indices), maximum_normalized_input_error=maximum, maximum_logit_error=log_error)
    print("verified inputs", result, flush=True)
    assert max(maximum.values()) < 2e-4 and log_error < 5e-5, result
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--batch", type=int, default=24)
    cli.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    cli.add_argument("--name", default="production")
    cli.add_argument("--pilot-arms", type=Path)
    cli.add_argument("--gpu-memory-fraction", type=float, default=.40)
    args = cli.parse_args()
    torch.set_num_threads(2)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "model_params" not in ck:
        native = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        state = ck["state_dict"] if "state_dict" in ck else ck
        ck = {**native, "state_dict": state}
    model = HistoryRanker(**ck["model_params"]).eval().to(args.device)
    model.load_state_dict(ck["state_dict"])
    models = {args.name:model}
    if args.pilot_arms:
        models = {}
        for name in ("real","ordinary","shuffled"):
            trained = HistoryRanker(**ck["model_params"]).eval().to(args.device)
            trained.load_state_dict(torch.load(args.pilot_arms/(name+".pt"), map_location="cpu", weights_only=True))
            models[name] = trained
    data = load_data(VAL, FEATURES, ck)
    replay = Replay(data)
    raw = pl.read_parquet(str(VAL / "impressions/*.parquet"), columns=PERSON)
    own = Snapshots(raw, embedding_bank(VAL))
    checks = audit(replay, own, model, args.device)
    frame = pl.read_parquet(WORK / "snapshots.parquet")
    if (WORK/"original-embedding-indices.npy").exists():
        donors = Snapshots(frame, np.load(WORK/"vectors.npy",mmap_mode="r"), np.load(WORK/"original-embedding-indices.npy"))
    else:
        donors = Snapshots(frame, embedding_bank(SOURCE))
    plan = (data.feeds.select("feed_id").with_row_index("index")
            .join(pl.read_parquet(WORK / "assignments.parquet"), on="feed_id", validate="1:m").sort("index","half"))
    ids = data.feeds["feed_id"].to_numpy()
    np.testing.assert_array_equal(plan["feed_id"], np.repeat(ids, 2))
    feed_rows = np.diff(data.offsets)
    split = half(replay.keys)
    elapsed = time.monotonic()
    src = {k:{} for k in models}
    def run(jobs, arm):
        # Center first, since different histories can shift a whole list by a constant.
        values = {k:np.empty(len(split), dtype="f4") if arm == "own" else src[k]["own"].copy() for k in models}
        lengths = feed_rows[jobs[:,0]]
        order = np.argsort(lengths, kind="stable")
        for a in range(0,len(order),args.batch):
            block = jobs[order[a:a+args.batch]]
            batch = [(data[ix] if arm == "own" else replay.features(ix, donors.get(doc), donors.bank))
                     for ix, h, doc in block]
            packed = pack(batch,args.device)
            for name,net in models.items():
                logits = forward(net,batch,args.device,packed)
                for (ix,h,doc), logit in zip(block, logits):
                    w = slice(data.offsets[ix], data.offsets[ix+1])
                    mask = slice(None) if h == -1 else split[w] == h
                    values[name][w][mask] = (logit - logit.mean(dtype="f8"))[mask]
        for name in models:
            src[name][arm] = values[name]
        print(arm, len(jobs), round(time.monotonic()-elapsed,1), flush=True)
    run(np.column_stack((np.arange(len(ids)),np.full((len(ids),2),-1))), "own")
    for name in ("matched", "sham"):
        jobs = plan.select("index","half",name).to_numpy().astype("i8")
        run(jobs[jobs[:,2]>=0], name)
    for name, values in src.items():
        out = data.keys.with_columns(*[pl.Series(k,v) for k,v in values.items()]).sort("feed_id","item_id")
        assert not out.select("feed_id","item_id").is_duplicated().any() and np.isfinite(out.select(list(values)).to_numpy()).all()
        out.write_parquet(WORK / (name+"-logits.parquet"), compression="zstd")
    (HERE / (("pilot" if args.pilot_arms else args.name)+"-audit.json")).write_text(json.dumps(checks,indent=2)+"\n")


if __name__ == "__main__":
    main()
