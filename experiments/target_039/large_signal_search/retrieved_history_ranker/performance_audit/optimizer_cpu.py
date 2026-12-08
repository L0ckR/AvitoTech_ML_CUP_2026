"""Check gradient, optimizer replay, and grouped Newton–Schulz on a real CPU batch."""
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from .. import train
from ..collab_input import pair
from ..collab_input.adapter import CollabInput, expand_model
from ..muon import make_optimizers
from .cpu import percentile_sorted, med_ms
from avito_ranker.model import dense


def grouped(updates, args):
    a,b,c = args["ns_coefficients"]
    blocks=defaultdict(list)
    result={}
    for j, update in enumerate(updates):
        # Keep the per-tensor norm in exactly the form used by the original Muon.
        mat=update.bfloat16()
        if update.size(0)>update.size(1):
            mat=mat.T
        mat.div_(mat.norm().clamp(min=args["eps"]))
        blocks[tuple(mat.shape)].append((j,mat))
    for group in blocks.values():
        x=torch.stack([y for _,y in group])
        for _ in range(args["ns_steps"]):
            gram=x @ x.transpose(1,2)
            u=torch.baddbmm(gram,gram,gram,beta=b,alpha=c)
            x=torch.baddbmm(x,u,x,beta=a)
        for (j,_),v in zip(group,x,strict=True):
            result[j]=v if updates[j].size(0)<=updates[j].size(1) else v.T
    return [result[j] for j in range(len(updates))]


def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    state=torch.load(pair.WORK/"paired.pt",map_location="cpu",weights_only=True)
    m1=expand_model(train.new_model())
    m1.load_state_dict(state["models"]["real"])
    m2=deepcopy(m1)
    opts1=make_optimizers(m1)
    opts2=make_optimizers(m2)
    for opt,other,stored in zip(opts1,opts2,state["opts"]["real"],strict=True):
        opt.load_state_dict(deepcopy(stored))
        other.load_state_dict(deepcopy(stored))
    shard,block,lut=train.prepare("val",0,train.vectors("val"),"cpu")
    graph=CollabInput(block)
    ids=np.flatnonzero((shard.size>=65)&(shard.size<=96))[:4]
    batch=graph.convert(ids,lut,np.full(len(shard),.5,dtype="f4"))
    original=dense._percentile_rank
    losses=[]
    for model,rank in ((m1,original),(m2,percentile_sorted)):
        with patch.object(dense,"_percentile_rank",rank):
            torch.manual_seed(7182)
            loss,_=train.train_loss(model.train(),batch,.5,1.)
            loss.backward()
            losses.append(float(loss.detach()))
    equal_grad=all((p.grad is None and q.grad is None) or
                   (p.grad is not None and q.grad is not None and torch.equal(p.grad,q.grad))
                   for p,q in zip(m1.parameters(),m2.parameters(),strict=True))
    # Independent of the exact replay experiment: try grouping Muon's unchanged
    # polynomial by dimension, allowing a different BLAS kernel.
    optimizer=opts1[1]
    pg=optimizer.param_groups[0]
    fn=sys.modules[optimizer.__class__.__module__]._zeropower_via_newtonschulz
    update=[]
    for p in pg["params"]:
        if p.grad is None:
            continue
        grad=p.grad.detach()
        buf=optimizer.state[p]["momentum_buffer"].clone()
        buf.lerp_(grad,1-pg["momentum"])
        update.append(grad.lerp(buf,pg["momentum"]))
    def single():
        return [fn(x,pg["ns_coefficients"],pg["ns_steps"],pg["eps"]) for x in update]
    def batch_updates():
        return grouped(update,pg)
    ref=single()
    candidate=batch_updates()
    errors=[(x.float()-y.float()).abs() for x,y in zip(ref,candidate,strict=True)]
    for model,opts in ((m1,opts1),(m2,opts2)):
        train.update(model,opts,len(ids),state["records"][-1]["steps"],.05,500)
    weights_equal=all(torch.equal(p,q) for p,q in zip(m1.parameters(),m2.parameters(),strict=True))
    states_equal=all(
        torch.equal(t,opt2.state_dict()["state"][idx][key])
        for opt1,opt2 in zip(opts1,opts2,strict=True)
        for idx,d in opt1.state_dict()["state"].items() for key,t in d.items() if torch.is_tensor(t))
    if not equal_grad or not weights_equal or not states_equal or losses[0]!=losses[1]:
        raise RuntimeError("Sorted-rank replay differs")
    result=dict(feeds=ids.tolist(),candidates=int(batch.candidate_mask.sum()),losses=losses,
                sorted_rank_gradients_exact=equal_grad,sorted_rank_updated_parameters_exact=weights_equal,
                sorted_rank_updated_optimizer_states_exact=states_equal,
                grouped_ns=dict(matrices=len(update),exact=sum(int(not e.any()) for e in errors),
                                differing_elements=sum(int(e.count_nonzero()) for e in errors),
                                max_abs_difference=max(float(e.max()) for e in errors),
                                matrixwise_ms=med_ms(single),same_shape_batch_ms=med_ms(batch_updates)))
    Path(__file__).with_name("optimizer-cpu.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)


if __name__=="__main__":
    main()
