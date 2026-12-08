"""Isolated bit-for-bit Muon check. Temporary models and no persistent training writes."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from .. import train
from ..collab_input import pair
from ..collab_input.adapter import CollabInput, expand_model
from ..muon import make_optimizers
from .optimizer_cpu import grouped


def grouped_step(module, params, grads, muon_momentum_bufs, **options):
    if options["has_complex"]:
        raise ValueError("Expected real source ranker parameters")
    lr=module._to_scalar(options["lr"])
    momentum=options["momentum"]
    inputs=[]
    for grad,buf in zip(grads,muon_momentum_bufs,strict=True):
        buf.lerp_(grad,1-momentum)
        inputs.append(grad.lerp(buf,momentum) if options["nesterov"] else buf)
    updates=grouped(inputs,options)
    for param,update in zip(params,updates,strict=True):
        local_lr=module._adjust_lr(lr,options["adjust_lr_fn"],param.shape)
        param.mul_(1-lr*options["weight_decay"])
        param.add_(update,alpha=-local_lr)


def compare(left,right):
    if isinstance(left,torch.Tensor):
        return torch.equal(left,right)
    if isinstance(left,dict):
        return left.keys()==right.keys() and all(compare(left[k],right[k]) for k in left)
    if isinstance(left,(list,tuple)):
        return len(left)==len(right) and all(compare(x,y) for x,y in zip(left,right))
    return left==right


def run(device):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    state=torch.load(pair.WORK/"paired.pt",map_location="cpu",weights_only=True)
    base=expand_model(train.new_model())
    base.load_state_dict(state["models"]["real"])
    models=[deepcopy(base).to(device) for _ in range(2)]
    opts=[make_optimizers(m) for m in models]
    for arm in opts:
        for o,s in zip(arm,state["opts"]["real"],strict=True):
            o.load_state_dict(deepcopy(s))
    module=sys.modules[opts[0][1].__class__.__module__]
    shard,block,lut=train.prepare("val",0,train.vectors("val"),device)
    graph=CollabInput(block)
    rows=[]
    for j,(lo,hi) in enumerate(((17,32),(65,96),(161,192))):
        ids=np.flatnonzero((shard.size>=lo)&(shard.size<=hi))[:8]
        b=graph.convert(ids,lut,np.full(len(shard),.5,dtype="f4"))
        row=dict(feeds=len(ids),candidates=int(b.candidate_mask.sum()),update_seconds=[])
        for k,(model,opt) in enumerate(zip(models,opts,strict=True)):
            torch.manual_seed(30000+j)
            loss,_=train.train_loss(model.train(),b,.5,1.)
            loss.backward()
            def grouped_wrapper(*args,**kwargs):
                grouped_step(module,*args,**kwargs)
            fn=module._single_tensor_muon if k==0 else grouped_wrapper
            with patch.object(module,"_single_tensor_muon",fn):
                if device=="cuda":torch.cuda.synchronize()
                start=perf_counter()
                train.update(model,opt,128,state["records"][-1]["steps"]+j,.05,500)
                if device=="cuda":torch.cuda.synchronize()
                row["update_seconds"].append(perf_counter()-start)
        row["model_exact"]=compare(models[0].state_dict(),models[1].state_dict())
        row["optimizers_exact"]=compare([o.state_dict() for o in opts[0]],[o.state_dict() for o in opts[1]])
        row["max_weight_difference"]=max(float((x.detach()-y.detach()).abs().max()) for x,y in
                                         zip(models[0].parameters(),models[1].parameters(),strict=True))
        rows.append(row)
        if not row["model_exact"] or not row["optimizers_exact"]:
            break
    result=dict(device=device,anchor_sha=pair.ev.sha(pair.WORK/"paired.pt"),updates=rows,
                all_three_exact=len(rows)==3 and all(r["model_exact"] and r["optimizers_exact"] for r in rows))
    path=Path(__file__).with_name("muon-replay-"+device+".json")
    path.write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)
    if not result["all_three_exact"]:
        raise RuntimeError("Grouped Muon does not preserve the reference trajectory on this device")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cuda","cpu"),default="cpu")
    run(p.parse_args().device)
