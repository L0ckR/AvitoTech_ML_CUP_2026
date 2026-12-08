"""Refine the chronological encoder on pairs of listings the same buyer actually visited."""
import argparse
import json
import math
import numpy as np
import torch
from torch.nn import functional as F
from ..model import Sequence,bank_data,history_data,tensor_file
from ..data import WORK,HERE
from ..organic import margins,metrics,BATCH

DATA=WORK/"within-buyer"
REPORT=HERE/"within_buyer"


def random_signs(task):
    rng=np.random.default_rng(93511)
    # Randomly reassign which listing is treated as the next one, balanced inside
    # each comparison difficulty and each prefix cutoff. Keep the two items fixed.
    permutation=np.ones((len(task),3),dtype="i1")
    for k in range(3):
        for j in np.unique(task[:,1]):
            idx=np.flatnonzero((task[:,1]==j)&(task[:,k+3]>0))
            rng.shuffle(idx);permutation[idx[:len(idx)//2],k]=-1
    return torch.from_numpy(permutation).cuda()


@torch.inference_mode()
def validate(net,valbank,hist):
    candidate=tensor_file(WORK/"val-candidate.npy").long()
    n=np.load("/tmp/avito-supervised-tower-choices/val/size.npy")
    q=[]
    net.eval()
    for j in range(0,len(n),512):
        ix=torch.arange(j,min(len(n),j+512),device="cuda")
        with torch.autocast("cuda",dtype=torch.bfloat16):
            q.append(net.state(ix,torch.full_like(ix,-1),hist,valbank,False))
    states=torch.cat(q)
    own=torch.from_numpy(np.repeat(np.arange(len(n),dtype="i4"),n)).cuda()
    pred=[]
    for j in range(0,len(candidate),8192):
        sl=slice(j,j+8192)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            pred.append(net.similarity(states[own[sl].long()],net.target(candidate[sl],valbank)).cpu().numpy())
    return np.concatenate(pred)


def main():
    torch.set_num_threads(2)
    data=np.load(DATA/"train-tasks.npy")
    train=torch.from_numpy(data).cuda()
    sham=random_signs(data)
    hold=tensor_file(DATA/"hold-tasks.npy")
    hist=history_data("organic");bank=bank_data("train")
    valhist=history_data("val");valbank=bank_data("val")
    weights=torch.tensor([.45,.40,.15],device="cuda")
    order=np.random.default_rng(75284).permutation(len(train)).astype("i4")
    order=torch.from_numpy(order).cuda()
    for arm in ("real","sham"):
        torch.manual_seed(42);net=Sequence().cuda()
        net.load_state_dict(torch.load(WORK/"organic-ordered.pt",weights_only=True,map_location="cuda"))
        baseline=metrics(net,hold,hist,bank,False)
        net.train()
        optimizer=torch.optim.AdamW(net.parameters(),lr=.00025,weight_decay=.01,fused=True)
        steps=math.ceil(len(order)/BATCH)
        for k,ix in enumerate(torch.split(order,BATCH)):
            ix=ix.long()
            rows=train[ix]
            optimizer.param_groups[0]["lr"]=.00025*(.15+.85*(1+math.cos(math.pi*k/steps))*.5)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                delta,valid=margins(net,rows,hist,bank,False)
                weight=weights*valid
                orient=sham[ix] if arm=="sham" else 1
                loss=((F.softplus(-delta*orient)*weight).sum(1)/weight.sum(1)).mean()
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);optimizer.step()
        assert torch.isfinite(loss)
        held=metrics(net,hold,hist,bank,False)
        torch.save(net.state_dict(),DATA/f"{arm}.pt")
        np.save(DATA/f"{arm}-val.npy",validate(net,valbank,valhist))
        report=dict(steps=steps,examples=len(train),start=baseline,held=held)
        (REPORT/f"{arm}-training.json").write_text(json.dumps(report,indent=2)+"\n")
        print(arm,report,flush=True)


if __name__=="__main__": main()
