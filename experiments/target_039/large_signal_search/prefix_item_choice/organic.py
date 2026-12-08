"""Pretrain two identical query encoders on identical held-out future-item decisions."""
import argparse
import json
import math
import time
import numpy as np
import torch
from torch.nn import functional as F
from .model import Sequence,bank_data,history_data,tensor_file
from .data import WORK,HERE

BATCH=512
SEED=42


def margins(net, rows, history, bank, shuffled):
    q=net.state(rows[:,0].long(),rows[:,1].long(),history,bank,shuffled)
    targets=net.target(rows[:,2:].long(),bank)
    scores=net.similarity(q[:,None,:],targets)
    return scores[:,:1]-scores[:,1:],rows[:,3:]>0


@torch.inference_mode()
def metrics(net, tasks, hist, bank, shuffled):
    sums=torch.zeros(4,3,dtype=torch.float64,device="cuda")
    net.eval()
    for rows in torch.split(tasks,768):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            d,ok=margins(net,rows,hist,bank,shuffled)
        sums+=torch.stack((ok.sum(0),(ok*((d>0).float()+.5*(d==0))).sum(0),
                           (ok*F.softplus(-d)).sum(0),(ok*d).sum(0)))
    values=sums.cpu().numpy()
    return dict(pairs=values[0].astype(int).tolist(),accuracy=(values[1]/values[0]).tolist(),
                logloss=(values[2]/values[0]).tolist(),mean_margin=(values[3]/values[0]).tolist())


def main(arm):
    torch.manual_seed(SEED);torch.set_num_threads(2)
    bank=bank_data("train");hist=history_data("organic")
    train=tensor_file(WORK/"train-tasks.npy")
    hold=tensor_file(WORK/"hold-tasks.npy")
    net=Sequence().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.01,fused=True)
    weights=torch.tensor([.45,.40,.15],device="cuda")
    shuffled=arm=="shuffled"
    # In each pre-frozen decision, use all available rival types with fixed weights.
    steps=math.ceil(len(train)/BATCH);summary=[];start=time.monotonic()
    net.train()
    chunks=5
    for k,rows in enumerate(torch.split(train,BATCH)):
        opt.param_groups[0]["lr"]=.0008*min(1.,(k+1)/80)*(.18+.82*(1+math.cos(math.pi*k/steps))*.5)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            d,valid=margins(net,rows,hist,bank,shuffled)
            w=valid*weights
            loss=((F.softplus(-d)*w).sum(1)/w.sum(1)).mean()
        loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        if (k+1)%max(1,steps//chunks)==0:
            summary.append([k+1,float(loss.detach().cpu())])
            print(arm,k+1,"of",steps,summary[-1][-1],flush=True)
    assert torch.isfinite(loss)
    torch.save(net.state_dict(),WORK/f"organic-{arm}.pt")
    held=metrics(net,hold,hist,bank,shuffled)
    res=dict(arm=arm,seed=SEED,steps=steps,examples=len(train),hold=held,loss_samples=summary,
             seconds=time.monotonic()-start)
    (HERE/f"organic-{arm}.json").write_text(json.dumps(res,indent=2)+"\n")
    print(arm,held,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("arm",choices=["ordered","shuffled"]);main(p.parse_args().arm)
