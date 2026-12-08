"""Check label independence, menu permutation and empty-history behavior on actual held-out menus."""
import json

import numpy as np
import torch

from . import train
from .model import Choice,batch
from ..sequential_transducer.data import Shard,vectors


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    source=train.WORK/"8.pt"
    checkpoint=torch.load(source,map_location="cpu",weights_only=True)
    shard=Shard("val",0)
    ids=np.array([np.argmin(abs(shard.size-35)),np.argmin(abs(shard.size-110)),np.argmax(shard.size)])
    b=batch(shard,ids,vectors("val"))
    rng=torch.Generator().manual_seed(431)
    order=torch.randperm(b["pad"].shape[1],generator=rng)
    changed={**b,"target":~b["pad"],"pos":torch.full_like(b["pos"],255)}
    empty={k:(v[:,:0] if k in ("hcat","htype","hsource","history","hpad") else v) for k,v in b.items()}
    ordered={k:(v[:,order] if k in ("item","x","rank","cat","pos","target","pad") else v) for k,v in b.items()}
    reports={}
    for name in train.ARMS:
        model=Choice(name=="conditional").eval()
        model.load_state_dict(checkpoint["arms"][name],strict=True)
        y=model(b)
        torch.testing.assert_close(model(changed),y,rtol=0,atol=0)
        permuted=model(ordered)
        maxima=float((permuted-y[:,order]).abs().max())
        torch.testing.assert_close(permuted,y[:,order],atol=5e-6,rtol=1e-6)
        if not torch.isfinite(model(empty)).all():
            raise ValueError("An empty history should use the user expert")
        if name=="conditional":
            mass=y.exp().masked_fill(b["pad"],0).sum(1)
            torch.testing.assert_close(mass,torch.ones_like(mass),atol=2e-6,rtol=0)
        reports[name]=dict(max_permutation_difference=maxima,held_label_and_position_invariance=True,
            finite_empty_history=True,parameters=sum(p.numel() for p in model.parameters()))
    out=dict(source_sha=train.sha(source),feeds=shard.feed[ids].tolist(),candidates=int((~b["pad"]).sum()),
             arms=reports,source_stage=8,probability_sum_tested=True)
    path=train.HERE/"input-check.json"
    path.write_text(json.dumps(out,indent=2)+"\n")
    print(out)


if __name__=="__main__":
    main()
