"""Check the actual model's permutation, label isolation and backward pass on a real feed."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from dataclasses import fields, replace

from ..sequential_transducer.data import vectors
from .history import load_shard, compact_block
from .inputs import new_model, convert
from .train import train_loss


def check(device):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model = new_model().to(device)
    shard = load_shard("val",0)
    block,lut = compact_block(shard,vectors("val"),device)
    ix = np.argsort(shard.size)[len(shard)//2:len(shard)//2+8]
    b = convert(block,ix,lut,np.full(len(shard),.5,"f4"))
    b.position = torch.arange(b.candidate_mask.shape[1],device=device).expand_as(b.target).float()
    model.eval()
    with torch.no_grad():
        val = model(b)
        clean = model(replace(b,target=None,position=None))
        assert torch.equal(val,clean)
        order = torch.randperm(val.shape[1], device=device)
        names = {f.name for f in fields(b) if f.name.startswith("candidate_")} | {"inputs","target","position"}
        copy = replace(b, **{name:getattr(b,name)[:,order] for name in names})
        err = (model(copy)-val[:,order]).abs().max().item()
        assert err<1e-4, err
    model.train()
    start=time.monotonic()
    loss, _ = train_loss(model,b,.5)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    out=dict(device=device, feeds=len(ix), candidates=int(b.candidate_mask.sum()), maximum_permutation_error=err,
             label_removal_bit_exact=True, model_parameters=sum(p.numel() for p in model.parameters()), grad_norm=norm.item(),
             backward_seconds=time.monotonic()-start)
    print(out,flush=True)
    Path(__file__).with_name("model-"+device+".json").write_text(json.dumps(out,indent=2)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--device",default="cpu")
    check(parser.parse_args().device)
