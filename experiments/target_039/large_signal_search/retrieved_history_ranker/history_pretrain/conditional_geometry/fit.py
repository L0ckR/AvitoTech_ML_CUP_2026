"""Learn a context-modulated geometric preference with capacity-matched additive and shuffled heads."""
import hashlib
import json
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import data
from ... import evaluate as ev


ARMS=("ordinary","conditional","shuffled")
FIELDS=("a","b","fa","fb","h","u","cat")


class Comparator(nn.Module):
    def __init__(self, conditional):
        super().__init__()
        self.conditional=conditional
        self.category=nn.Embedding(256,8)
        self.point=nn.Sequential(nn.Linear(128*3+10+8,64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,1))
        self.direction=nn.Linear(128,16,bias=False)
        self.history=nn.Linear(128,16,bias=False)
        self.gate=nn.Sequential(nn.Linear(128*2+10+8,48),nn.GELU(),nn.Linear(48,16),nn.Tanh())

    def forward(self,a,b,fa,fb,h,u,cat):
        width=math.sqrt(128)
        a,b,u=[F.normalize(x.float(),dim=-1)*width for x in (a,b,u)]
        h=h.float()*width
        cat=self.category(cat.long())
        def point(v,f):
            return self.point(torch.cat((v,v*u,v*h,f,cat),dim=-1)).squeeze(-1)
        midpoint=(a+b)*.5
        g=self.gate(torch.cat((u,midpoint,(fa+fb)*.5,cat),dim=-1))
        t=self.history(h)
        difference=self.direction(a-b)
        axis=t+g
        if self.conditional:
            axis=axis+t*g
        return point(a,fa)-point(b,fb)+(axis*difference).sum(-1)/4


def args_for(values,rows):
    return [torch.from_numpy(np.ascontiguousarray(values[k][rows])) for k in FIELDS]


@torch.inference_mode()
def predict(model, values):
    model.eval()
    return np.concatenate([model(*args_for(values,slice(i,i+1024))).numpy() for i in range(0,len(values["a"]),1024)])


def read(name):
    note=json.loads((data.HERE/"source-data.json").read_text())
    path=data.WORK/f"{name}.npz"
    if note[name]["sha"]!=ev.sha(path) or note["protocol_sha"]!=ev.sha(data.HERE/"protocol.md"):
        raise ValueError("Unexpected source inputs")
    with np.load(path) as z:
        return dict(z)


def score(logit,v):
    correct=((v["y"]*2.-1)*logit>0)+.5*(logit==0)
    _,ix=np.unique(v["feed"],return_inverse=True)
    n=np.bincount(ix)
    w=v["importance"]/n[ix]
    return dict(pair_macro=float((np.bincount(ix,weights=correct)/n).mean()),
       pair_micro=float(correct.mean()), proxy_impact_weighted=float(np.average(correct,weights=w)),
       logloss=float(np.mean(np.logaddexp(0.,-(v["y"]*2.-1)*logit))))


def main():
    v,held=read("fit"),read("held")
    proofs,output={},{}
    for name in ARMS:
        torch.manual_seed(data.SEED)
        model=Comparator(conditional=name!="ordinary")
        initial=hashlib.sha256(b"".join(t.detach().numpy().tobytes() for t in model.state_dict().values())).hexdigest()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        rng=np.random.default_rng(data.SEED)
        label=v["y"].copy()
        if name=="shuffled":
            shuffle=np.random.default_rng(data.SEED+1)
            for c in np.unique(v["cat"]):
                choose=np.flatnonzero(v["cat"]==c)
                label[choose]=shuffle.permutation(label[choose])
                assert label[choose].sum()==v["y"][choose].sum()
        wt=(v["weight"]/v["weight"].mean()).astype("f4")
        loss_series=[]
        start=time.monotonic()
        for e in range(5):
            model.train()
            total=0.
            order=rng.permutation(len(label))
            for lo in range(0,len(order),256):
                rows=order[lo:lo+256]
                inputs=args_for(v,rows)
                pred=model(*inputs)
                loss=F.binary_cross_entropy_with_logits(pred,torch.from_numpy(label[rows].astype("f4")),weight=torch.from_numpy(wt[rows]))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step()
                total+=float(loss.detach())*len(rows)
            loss_series.append(total/len(label))
        inputs=args_for(held,slice(0,128))
        a,b,fa,fb,h,u,c=inputs
        with torch.inference_mode():
            np.testing.assert_allclose((model(a,b,fa,fb,h,u,c)+model(b,a,fb,fa,h,u,c)).numpy(),0.,atol=2e-6,rtol=0)
        path=data.WORK/f"{name}.pt"
        torch.save(model.state_dict(),path.with_suffix(".partial"))
        path.with_suffix(".partial").replace(path)
        proofs[name]=dict(weights=ev.sha(path),initial=initial,parameters=sum(p.numel() for p in model.parameters()),
             reordered_labels=float(np.mean(label!=v["y"])),loss=loss_series,seconds=time.monotonic()-start)
        output[name]=score(predict(model,held),held)
        print(name,output[name],flush=True)
    if len({p["initial"] for p in proofs.values()})!=1 or len({p["parameters"] for p in proofs.values()})!=1:
        raise ValueError("Controls differ in inputs, initial parameters or capacity")
    ev.write_report(data.HERE/"source-fit.json",dict(held=output,proofs=proofs,source_sha=ev.sha(data.HERE/"source-data.json")))


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    main()
