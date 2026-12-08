"""Score complete official slates with a saved v9 source model; optionally compare validation."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import polars as pl
import torch

from . import learn
from .data import prepare,source_model,microbatches
from .. import train,evaluate as ev
from ..collab_input.continue_graph import job_for,tag


def check_complement(step):
    subprocess.run(
        [sys.executable, "-m", f"{__package__}.complement16.check", "--step", str(step)],
        env={**os.environ, "CUDA_VISIBLE_DEVICES":"", "OMP_NUM_THREADS":"1",
             "OPENBLAS_NUM_THREADS":"1", "POLARS_MAX_THREADS":"2"}, check=True,
    )


def judge(path):
    seed,step=42,128
    ref=train.PRED/f"{tag(seed)}-{step}-val.parquet"
    proof=json.loads((job_for(seed)/f"{step}-val-source.json").read_text())
    if ev.sha(ref)!=proof["forecast_sha"] or ev.sha(job_for(seed)/f"{step}.pt")!=proof["source_sha"]:
        raise ValueError("Graph42/128 checkpoint/forecast provenance differs")
    if ev.sha(ev.DATA)!=ev.DATA_SHA:
        raise ValueError("Official validation labels/masks changed")
    with np.load(ev.DATA) as packed:
        d=dict(packed)
    ev.validate_groups(d)
    keys=pl.DataFrame(dict(feed_id=d["f"],item_id=d["i"]))
    a=ev.keyed_scores(path,keys)
    g=ev.keyed_scores(ref,keys)
    score=ev.official_scorer()
    groups={"all":np.ones(len(a),bool),**{k:np.repeat(d[k],np.diff(d["off"])) for k in ev.GROUPS}}
    out={}
    for name,mask in groups.items():
        f,i,y=(d[k][mask] for k in ("f","i","y"))
        native=ev.assess(a[mask],f,i,y,score)
        graph=ev.assess(g[mask],f,i,y,score)
        delta=ev.compare(native,graph,y)
        out[name]=dict(feeds=len(native["ndcg"]),candidates=len(y),native_v9=float(native["ndcg"].mean()),
                       graph42_128=float(graph["ndcg"].mean()),difference=delta)
    return dict(reference=proof,waves=out)


@torch.no_grad()
def run(args):
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    learn.configure_cuda(args.device,args.cuda_memory_gib)
    folder=learn.ROOT/args.name
    ck=folder/f"{args.at}.pt"
    stamp=ev.sha(ck)
    job=folder/f"{args.at}-{args.split}"
    out=job.with_suffix(".parquet")
    receipt=job.with_suffix(".json")
    with (folder/f"{args.at}-{args.split}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if receipt.is_file() and out.is_file():
            p=json.loads(receipt.read_text())
            if p["ckpt_sha"]!=stamp or p["pred_sha"]!=ev.sha(out):
                raise ValueError("Saved score receipt does not match")
        else:
            state=torch.load(ck,map_location="cpu",weights_only=True)
            model=source_model().to(args.device).eval()
            learn.cpu_heads(model,args.device)
            model.load_state_dict(state["model"])
            blocks=[]
            bank=train.vectors(args.split)
            for part in train.parts(args.split):
                shard,ds=prepare(args.split,part,bank,args.device,context_root=getattr(args,"context_cache",None))
                scores=np.full(len(shard.iid),np.nan,dtype="f4")
                for group in ds.batches(np.arange(len(shard)),shuffle=False):
                    for ids in microbatches(ds,group,args.micro_slots,args.micro_feeds):
                        b=ds.gather(ids)
                        # Keep target outside the model input at inference. This also
                        # permits the same call for the label-free test split.
                        b.pop("y",None)
                        with torch.autocast(args.device,dtype=torch.bfloat16):
                            x=model(b)
                        m=b["cmask"]
                        pos=b["ci"][m].cpu().numpy()
                        if np.isfinite(scores[pos]).any():
                            raise ValueError("Duplicate candidate scores")
                        scores[pos]=x[m].float().cpu().numpy()
                if not np.isfinite(scores).all():
                    raise ValueError("Incomplete source forecast")
                blocks.append(pl.DataFrame(dict(feed_id=np.repeat(shard.feed,shard.size),item_id=shard.iid,score=scores)))
                if (part+1)%8==0:
                    print("scored",args.split,part+1,flush=True)
                del shard,ds
            table=pl.concat(blocks)
            if len(table)!={"val":1389971,"test":2904806}[args.split] or table.select(ev.KEY).is_duplicated().any():
                raise ValueError("Incomplete or non-unique output keys")
            if args.split=="test":
                sample=pl.read_parquet(ev.TEMPLATE)
                table=sample.select(ev.KEY).join(table,on=ev.KEY,how="left",validate="1:1",maintain_order="left")
                if not table.select(ev.KEY).equals(sample.select(ev.KEY)) or table["score"].null_count():
                    raise ValueError("Keys do not match the sample submission")
            tmp=out.with_suffix(".partial.parquet")
            table.write_parquet(tmp)
            os.replace(tmp,out)
            ev.write_report(receipt,dict(ckpt_sha=stamp,pred_sha=ev.sha(out),rows=len(table),split=args.split))
        if args.compare:
            if args.split!="val":raise ValueError("Comparison requires official validation")
            report=judge(out)
            report["v9"]=json.loads(receipt.read_text())
            ev.write_report(folder/f"{args.at}-comparison.json",report)
            print(json.dumps(report["waves"],ensure_ascii=False),flush=True)
            if args.name == "v9-adam23-gpu" and args.at in (128,512):
                check_complement(args.at)
        print(out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",default="v9-adam23")
    p.add_argument("--at",type=int,default=2)
    p.add_argument("--split",choices=("val","test"),default="val")
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--micro-slots",type=int,default=3072)
    p.add_argument("--micro-feeds",type=int,default=32)
    p.add_argument("--cuda-memory-gib",type=float)
    p.add_argument("--context-cache",type=Path,help="Read validated v9 context shards where available")
    p.add_argument("--compare",action="store_true")
    args=p.parse_args()
    run(args)
    if args.compare and args.name=="v9-adam23-gpu" and args.at >= 128:
        from .complement16 import against_swa, member_pool
        if args.at in against_swa.check.STEPS:
            result=against_swa.validate(args.at)
            pool_result=member_pool.validate(args.at)
            if result["eligible"] or pool_result["eligible"]:
                args.split="test"
                args.compare=False
                run(args)
                if result["eligible"]:
                    against_swa.release(args.at,result)
                if pool_result["eligible"]:
                    member_pool.release(args.at,pool_result)
