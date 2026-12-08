"""Evaluate a fused CUDA implementation of the ranker's exact within-feed percentile."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
import triton
import triton.language as tl
from avito_ranker.model import dense
from avito_ranker.data.loader import plan_batches

from neural_prepare import write_json
from experiments.target_039.large_signal_search.retrieved_history_ranker import inputs
from .. import raw_shards
from . import train


@triton.jit
def _percentile(x, real, count, result, n, sx0, sx1, sm0, sm1, sc, rows:tl.constexpr, slots:tl.constexpr):
    feed=tl.program_id(0)
    i=tl.program_id(1)*rows+tl.arange(0,rows)
    j=tl.arange(0,slots)
    mine=tl.load(x+feed*sx0+i*sx1,mask=i<n,other=0)
    other=tl.load(x+feed*sx0+j*sx1,mask=j<n,other=0)
    valid=tl.load(real+feed*sm0+j*sm1,mask=j<n,other=0).to(tl.int1)
    below=tl.sum(((other[None,:]<mine[:,None])&valid[None,:]).to(tl.int32),axis=1)
    ties=tl.sum(((other[None,:]==mine[:,None])&valid[None,:]).to(tl.int32),axis=1)
    denominator=tl.maximum(tl.load(count+feed*sc)-1.,1.)
    rank=tl.div_rn(below.to(tl.float32)+.5*(ties.to(tl.float32)-1.),denominator)
    tl.store(result+feed*n+i,rank,mask=i<n)


def fused(x, mask, count):
    result=torch.empty(x.shape,dtype=torch.float32,device=x.device)
    width=x.shape[1]
    _percentile[(x.shape[0],triton.cdiv(width,8))](x,mask,count,result,width,*x.stride(),*mask.stride(),
                                                    count.stride(0),8,triton.next_power_of_2(width),num_warps=4)
    return result


def audit(args):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    dev="cuda"
    torch.cuda.set_per_process_memory_fraction(.09)
    original=dense._percentile_rank
    rng=torch.Generator(device=dev).manual_seed(1461)
    for n in (1,3,17,63,128,299,300):
        x=torch.randint(-3,4,(5,n,3),device=dev,generator=rng).float()[:,:,1]
        x[:,-1]=float("nan")
        m=torch.arange(n,device=dev)[None,:]<torch.tensor([n,max(1,n-2),1,max(1,n//2),n],device=dev)[:,None]
        count=m.float().sum(1,keepdim=True)
        torch.testing.assert_close(fused(x,m,count),original(x,m,count),rtol=0,atol=0)
    directory=args.raw/"val/impressions"
    s=raw_shards.load_shard(args.raw,"val",sorted(directory.glob("part-*.parquet"))[0])
    block,lut=train.compact_block(s,raw_shards.vectors(args.raw,"val"),dev)
    model=train.make_model(192,601,dev)
    weights=train.load_stats(args,model,args.step)
    donors=train.DonorIndex(args.donors)
    bound=train.BoundModel(model,torch.tensor(donors.for_shard(s),device=dev))
    ids=plan_batches(s.size,np.arange(len(s)),max_candidates=3000,max_feeds=24)
    ids=[ids[j] for j in np.linspace(0,len(ids)-1,min(8,len(ids)),dtype=int)]
    batches=[inputs.convert(block,a,lut) for a in ids]
    timings={k:{"dense":[],"full":[]} for k in ("reference","fused")}
    funcs={"reference":original,"fused":fused}
    try:
        model.eval()
        with torch.inference_mode():
            for batch in batches:
                dense._percentile_rank=original
                expected=bound.dense_features(batch)
                dense._percentile_rank=fused
                actual=bound.dense_features(batch)
                torch.testing.assert_close(expected,actual,atol=0,rtol=0)
                with torch.autocast(dev,dtype=torch.bfloat16):
                    torch.testing.assert_close(bound(batch,expected),bound(batch,actual),atol=0,rtol=0)
            for j in range(6):
                for arm in (("reference","fused") if j%2==0 else ("fused","reference")):
                    dense._percentile_rank=funcs[arm]
                    for mode in ("dense","full"):
                        torch.cuda.synchronize()
                        start=perf_counter()
                        for batch in batches:
                            feat=bound.dense_features(batch)
                            if mode=="full":
                                with torch.autocast(dev,dtype=torch.bfloat16):
                                    bound(batch,feat)
                        torch.cuda.synchronize()
                        timings[arm][mode].append(perf_counter()-start)
        # Compare gradients at fixed parameters and identical dropout without an optimizer update.
        model.train()
        batch=batches[0]
        mix=torch.zeros(len(batch.feed_size),3,device=dev)
        mix[:,1]=1
        batch=replace(batch,domain_mix=mix)
        gradients={}
        for arm in ("reference","native_repeat","fused"):
            model.zero_grad(set_to_none=True)
            dense._percentile_rank=fused if arm=="fused" else original
            torch.manual_seed(6173)
            loss,_=train.source.train_loss(bound,batch,.5)
            loss.backward()
            gradients[arm]={k:p.grad.detach().cpu() for k,p in model.named_parameters() if p.grad is not None}
        difference={arm:max(float((g-gradients[arm][k]).abs().max()) for k,g in gradients["reference"].items())
                    for arm in ("native_repeat","fused")}
        if difference["fused"]>max(1e-4,3*difference["native_repeat"]):
            raise ValueError(f"Fused percentile changes gradients beyond the native repeat: {difference}")
    finally:
        dense._percentile_rank=original
    report=dict(feeds=sum(len(a) for a in ids),candidates=sum(int(b.candidate_mask.sum()) for b in batches),
                candidate_widths=[b.candidate_mask.shape[1] for b in batches],
                checkpoint_sha=weights,gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,triton_version=triton.__version__,
                synthetic_widths=[1,3,17,63,128,299,300],dense_and_logits_exact=True,gradient_max_abs=difference,
                median_seconds={arm:{k:median(v) for k,v in measures.items()} for arm,measures in timings.items()},
                seconds=timings,workload="Eight real packs, six alternating repeats while other training shares the GPU.")
    write_json(Path(__file__).with_name("percentile-kernel.json"),report)
    print(json.dumps({k:report[k] for k in ("feeds","candidates","gradient_max_abs","median_seconds")}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,default=Path(".cache/target040/raw/competition"))
    p.add_argument("--donors",type=Path,default=Path(".cache/target040/donors"))
    p.add_argument("--run",type=Path,default=Path(".cache/target040/graph192-601"))
    p.add_argument("--step",type=int,default=512)
    audit(p.parse_args())
