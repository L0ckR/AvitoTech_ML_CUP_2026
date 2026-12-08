"""Check CUDA graph optimizer updates against eager PyTorch on gradients from complete real feeds."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
import torch

from neural_prepare import write_json
from experiments.target_039.large_signal_search.retrieved_history_ranker import domain, inputs, muon
from experiments.target_039.large_signal_search.retrieved_history_ranker import train as training
from experiments.target_039.large_signal_search.retrieved_history_ranker.history import compact_block
from .. import raw_shards
from ..donors import DonorIndex
from .muon_capture import PlateauMuon
from .train import BoundModel, make_model


def workload(args, model):
    path = sorted((args.raw/"train/impressions").glob("part-*.parquet"))[0]
    bank = raw_shards.vectors(args.raw,"train")
    raw = pl.read_parquet(path,n_rows=512)
    size = raw["item_id"].list.len().to_numpy()
    ranges = ((17,32),(65,96),(161,192))
    selected = np.concatenate([np.flatnonzero((size>=lo)&(size<=hi))[:4] for lo,hi in ranges])
    if len(selected)!=12:
        raise ValueError("Expected four complete feeds from each length band")
    shard = raw_shards._RawShard("train",0,path,raw[selected],bank.shape[0])
    block,lut = compact_block(shard,bank,"cuda")
    bound = BoundModel(model,torch.as_tensor(DonorIndex().for_shard(shard,cache=False),device="cuda"))
    p = domain.exploration(shard)
    gradients = []
    for j in range(3):
        ids = np.arange(4*j,4*j+4)
        batch = inputs.convert(block,ids,lut,p)
        model.zero_grad(set_to_none=True)
        torch.manual_seed(8190+j)
        loss,_ = training.train_loss(bound,batch,.5)
        loss.backward()
        for param in model.parameters():
            if param.grad is not None:
                param.grad.div_(len(ids))
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        gradients.append([None if q.grad is None else q.grad.detach().clone() for q in model.parameters()])
    model.zero_grad(set_to_none=True)
    return gradients,shard.feed.tolist(),int(shard.size.sum())


@torch.no_grad()
def compare(opts):
    left,right = opts
    exact = True
    max_error = 0.
    n = 0
    for a,b in zip(left.param_groups[0]["params"],right.param_groups[0]["params"],strict=True):
        for x,y in ((a,b),(left.state[a]["momentum_buffer"],right.state[b]["momentum_buffer"])):
            n += x.numel()
            max_error = max(max_error,float((x-y).abs().max()))
            exact &= torch.equal(x,y)
    return dict(exact=exact,maximum_error=max_error,checked_elements=n)


def run(args):
    with (args.run/"resume.pt").open("rb") as f:
        sha = hashlib.file_digest(f,"sha256").hexdigest()
        f.seek(0)
        state = torch.load(f,map_location="cpu",weights_only=True)
    config = json.loads((args.run/"config.json").read_text())
    models = [make_model(config["width"],config["seed"],"cuda") for _ in range(2)]
    opts = []
    for model in models:
        model.load_state_dict(state["model"])
        opt = muon.make_optimizers(model)[1]
        opt.load_state_dict(deepcopy(state["opts"][1]))
        opts.append(opt)
    grads,feeds,rows = workload(args,models[0])
    captured = PlateauMuon(opts[1])
    times = [[],[]]
    checks = []
    for i in range(args.repeats):
        for k in ((0,1) if i%2==0 else (1,0)):
            for p,g in zip(models[k].parameters(),grads[i%3],strict=True):
                p.grad = g
            torch.cuda.synchronize()
            start = perf_counter()
            (opts[0].step if k==0 else captured.step)()
            torch.cuda.synchronize()
            times[k].append((perf_counter()-start)*1000)
        check = compare(opts)
        checks.append(check)
        if not check["exact"]:
            break
    measured = len(checks)>6
    result = dict(state_sha=sha, step=state["records"][-1]["step"],torch=str(torch.__version__),
                  card=torch.cuda.get_device_name(),feeds=feeds,candidate_rows=rows,
                  gradient_batches=len(grads),elapsed_ms=times,checks=checks,
                  eager_median_ms=float(np.median(times[0][4:])) if measured else None,
                  captured_median_ms=float(np.median(times[1][4:])) if measured else None,
                  all_exact=all(c["exact"] for c in checks),captured=captured.graph is not None)
    write_json(args.output,result)
    print({n:result[n] for n in ("step","all_exact","captured","eager_median_ms","captured_median_ms")},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=Path(".cache/target040/graph192-601"))
    p.add_argument("--raw",type=Path,default=Path(".cache/target040/raw/competition"))
    p.add_argument("--output",type=Path,default=Path(__file__).with_name("muon-cuda.json"))
    p.add_argument("--repeats",type=int,default=18)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    run(args)
