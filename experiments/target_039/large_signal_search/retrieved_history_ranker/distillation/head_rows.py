"""Read the last hidden layer of an owned graph ranker without training the backbone."""
import argparse
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from .. import evaluate as ev, train
from ..collab_input import continue_graph as graph

WORK = train.WORK / "kd-head-666-80"
PARTS = (264, 335)


def names(split, part):
    prefix = WORK / split / f"{int(part):03d}"
    return {k:prefix.with_suffix(ext) for k, ext in
            (("hidden", ".hidden.npy"), ("score", ".scores.npy"), ("receipt", ".json"))}


def write_array(path, array):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        np.save(handle, array)
        tmp = Path(handle.name)
    os.replace(tmp, path)


@torch.inference_mode()
def stage(model, origin, bank, split, part, device, microbatch):
    out = names(split, part)
    if out["receipt"].exists():
        import json
        prior = json.loads(out["receipt"].read_text())
        if prior["model_sha"] != origin or any(ev.sha(out[k]) != prior[k + "_sha"] for k in ("hidden","score")):
            raise ValueError(f"Existing features do not match the requested graph model: {out}")
        return
    start = time.monotonic()
    shard, block, lut = train.prepare(split, part, bank, device)
    make_batch = graph.converter_for(shard)
    layer = model.head[-1]
    last = []
    def retain(_layer, args):
        last.append(args[0].detach())
    hook = layer.register_forward_pre_hook(retain)
    hidden = np.empty((len(shard.iid), layer.in_features), dtype=np.float16)
    scores = np.full(len(shard.iid), np.nan, dtype=np.float32)
    try:
        for ids in train.batches(shard, np.arange(len(shard)), microbatch, np.random.default_rng(154), False):
            batch = make_batch(block, ids, lut)
            dense = model.dense_features(batch)
            with torch.autocast(device, dtype=torch.bfloat16):
                score = model(batch, dense)
            if len(last) != 1:
                raise ValueError("Unexpected number of calls to the final score layer")
            x = last.pop()
            mask = batch.candidate_mask
            rows = batch.candidate_row[mask].cpu().numpy()
            if np.isfinite(scores[rows]).any() or len(rows) != np.unique(rows).size:
                raise ValueError("Repeated candidate occurrence")
            hidden[rows] = x[mask].float().cpu().numpy()
            scores[rows] = score[mask].float().cpu().numpy()
    finally:
        hook.remove()
    if not np.isfinite(scores).all() or not np.isfinite(hidden).all():
        raise ValueError("Missing candidate or overflowing final layer inputs")
    out["receipt"].parent.mkdir(parents=True, exist_ok=True)
    write_array(out["hidden"], hidden)
    write_array(out["score"], scores)
    keys = {k:ev.sha(shard.path/f"{k}.npy") for k in ("feed", "iid", "offset")}
    receipt = dict(split=split, shard=int(part), feeds=len(shard), rows=len(scores), dimension=hidden.shape[1],
                   model_sha=origin, native_keys=keys, device=device, hidden_sha=ev.sha(out["hidden"]),
                   score_sha=ev.sha(out["score"]), seconds=time.monotonic()-start)
    ev.write_report(out["receipt"], receipt)
    print(split, part, len(scores), round(receipt["seconds"],1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("train","val","test"))
    parser.add_argument("--parts", type=int, nargs="+")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--microbatch", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    model, origin = graph.load_source_graph(666, 80, "cpu")
    parts = args.parts or (PARTS if args.split == "train" else train.parts(args.split))
    bank = train.vectors(args.split)
    for part in parts:
        stage(model.eval(), origin, bank, args.split, part, "cpu", args.microbatch)
