"""Score the saved exposure-only v9 in native batches, with resumable 8-shard blocks."""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import polars as pl
import torch

from . import arm, exposure
from .. import evaluate as ev, seed_pool, train
from ..v9_stream import data, learn


def destination(device,step,split):
    return arm.folder(device)/f"{step}-{split}.parquet"


def save_table(table,path):
    with NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
        dest=Path(tmp.name)
    try:
        table.write_parquet(dest)
        os.replace(dest,path)
    finally:
        dest.unlink(missing_ok=True)


@torch.inference_mode()
def block(device,step,split,start,count=8):
    args=arm.opts(device,step)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    learn.configure_cuda(device,args.cuda_memory_gib)
    folder=arm.folder(device)
    parts=list(train.parts(split))[start:start+count]
    chunks=folder/f"{step}-{split}-blocks"
    chunks.mkdir(exist_ok=True)
    path=chunks/f"{start:03d}.parquet"
    ck=folder/f"{step}.pt"
    proof=dict(checkpoint_sha=ev.sha(ck),split=split,parts=list(map(int,parts)),device=device,
               micro_feeds=args.micro_feeds,micro_slots=args.micro_slots,
               feature_sha={str(k):exposure.sha(split,int(k)) for k in parts})
    if path.is_file() and path.with_suffix(".json").is_file():
        old=json.loads(path.with_suffix(".json").read_text())
        if old!={**proof,"sha":ev.sha(path)}:
            raise ValueError("Stored prediction block has a different checkpoint or input")
        return path
    state=torch.load(ck,map_location="cpu",weights_only=True)
    model=arm.new_model().to(device).eval()
    learn.cpu_heads(model,device)
    model.load_state_dict(state["model"])
    bank=train.vectors(split)
    frames=[]
    for part in parts:
        shard,ds=arm.prepare(split,int(part),bank,device)
        scores=np.full(len(shard.iid),np.nan,"f4")
        for logical in ds.batches(np.arange(len(shard)),shuffle=False):
            for ids in data.microbatches(ds,logical,args.micro_slots,args.micro_feeds):
                b=ds.gather(ids)
                b.pop("y",None)
                with torch.autocast(device,dtype=torch.bfloat16):
                    signal=model(b)
                m=b["cmask"]
                rows=b["ci"][m].cpu().numpy()
                if np.isfinite(scores[rows]).any():
                    raise ValueError("Duplicate source output")
                scores[rows]=signal[m].float().cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Missing ranker score")
        frames.append(pl.DataFrame(dict(feed_id=np.repeat(shard.feed,shard.size),item_id=shard.iid,score=scores)))
    save_table(pl.concat(frames),path)
    ev.write_report(path.with_suffix(".json"),{**proof,"sha":ev.sha(path)})
    print("archived",device,step,split,start,len(parts),flush=True)
    return path


def combine(device,step,split):
    dest=destination(device,step,split)
    parts=list(train.parts(split))
    ck=ev.sha(arm.folder(device)/f"{step}.pt")
    chunks=arm.folder(device)/f"{step}-{split}-blocks"
    rows=[]; sources={}
    for start in range(0,len(parts),8):
        path=chunks/f"{start:03d}.parquet"
        note=json.loads(path.with_suffix(".json").read_text())
        if note["parts"]!=list(map(int,parts[start:start+8])) or note["checkpoint_sha"]!=ck or note["sha"]!=ev.sha(path):
            raise ValueError("Incomplete or incompatible chunk")
        rows.append(pl.read_parquet(path));sources[str(start)]=note["sha"]
    table=pl.concat(rows).sort(ev.KEY)
    keys,_=seed_pool.canonical(split)
    if not table.select(ev.KEY).cast(keys.schema).equals(keys) or not np.isfinite(table["score"].to_numpy()).all():
        raise ValueError("Predicted a different candidate set")
    save_table(table,dest)
    ev.write_report(dest.with_suffix(".json"),dict(pred_sha=ev.sha(dest),ckpt_sha=ck,rows=len(keys),split=split,blocks=sources))
    return dest


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","cuda"),required=True)
    p.add_argument("--step",type=int,required=True)
    p.add_argument("--split",choices=("val","test"),required=True)
    p.add_argument("--start",type=int)
    args=p.parse_args()
    if args.start is None: combine(args.device,args.step,args.split)
    else: block(args.device,args.step,args.split,args.start)
