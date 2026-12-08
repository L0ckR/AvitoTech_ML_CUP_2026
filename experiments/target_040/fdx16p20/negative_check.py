"""Check the fused reduction on duplicate negatives and time the production vocabulary width."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
from time import monotonic

import torch
from torch.nn.functional import normalize
from .encoder_memory import TiledNegatives


def inputs(n,k,d):
    def vectors(count):
        return normalize(torch.randn(count,d,device="cuda"),dim=-1).bfloat16().requires_grad_()
    query,negative = vectors(n),vectors(k)
    target = torch.randint(2*k,(n,),device="cuda",dtype=torch.int32)
    pool = torch.randint(2*k,(k,),device="cuda",dtype=torch.int32)
    pool[:min(n,k)//4] = target[:min(n,k)//4]
    return (query,negative,torch.randn(n,device="cuda",requires_grad=True),
            torch.tensor(19.8731,device="cuda",requires_grad=True),torch.randn(k,device="cuda"),
            torch.randn(k,device="cuda",requires_grad=True),target,pool)


def evaluate(args,chunk,fused):
    for v in args:
        v.grad=None
    if chunk:
        loss,beaten=TiledNegatives.apply(*args,chunk,fused)
    else:
        q,n,pos,s,logq,b,target,pool=args
        neg=(s*(q@n.T)-logq[None,:]+b[None,:]).masked_fill(pool[None,:]==target[:,None],-1.e4)
        loss=(torch.logsumexp(torch.cat([pos[:,None],neg],dim=1),dim=1)-pos).mean()
        beaten=(pos[:,None]>neg).float().mean(1).mean()
    loss.backward()
    return loss,beaten


def quality(n,k,d,chunk):
    args=inputs(n,k,d)
    baseline=evaluate(args,0,False)
    expected=[v.grad.detach().float().clone() for v in args if v.requires_grad]
    record={}
    for optimized in (False,True):
        actual=evaluate(args,chunk,optimized)
        torch.testing.assert_close(torch.stack(actual),torch.stack(baseline),rtol=2e-6,atol=1e-6)
        gradients=[v.grad.detach().float() for v in args if v.requires_grad]
        errors=[float((a-b).norm()/a.norm().clamp_min(1.e-8)) for a,b in zip(expected,gradients,strict=True)]
        if max(errors)>.02:
            raise ValueError(f"Sampled-softmax gradient differences: {errors}")
        record["fused" if optimized else "eager"]=dict(loss=actual[0].item(),beaten=actual[1].item(),
                                                      gradient_relative_l2=errors)
    return record


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark",action="store_true")
    opts=parser.parse_args()
    torch.manual_seed(4412)
    results=dict(device=torch.cuda.get_device_name(),reference="one untiled PyTorch matrix",
                 odd_shape=quality(1537,1021,96,512),wide_shape=quality(1537,16384,384,512))
    if opts.benchmark:
        args=inputs(8192,16384,384)
        settings=[(512,False),(512,True),(1024,True),(2048,True),(1024,False)]
        timing={str(s):[] for s in settings}
        for repeat in range(4):
            for size,fused in (settings if repeat%2==0 else settings[::-1]):
                torch.cuda.synchronize()
                t=monotonic()
                evaluate(args,size,fused)
                torch.cuda.synchronize()
                seconds=monotonic()-t
                if repeat:
                    timing[str((size,fused))].append(seconds)
        results.update(positions=8192,negatives=16384,dimension=384,seconds=timing,
                       medians={k:median(v) for k,v in timing.items()})
    print(results,flush=True)
    Path(__file__).with_name("sampled-softmax-check.json").write_text(json.dumps(results,indent=2)+"\n")
