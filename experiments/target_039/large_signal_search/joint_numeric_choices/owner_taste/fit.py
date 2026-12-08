"""Learn buyer-specific numeric utilities from real three-way displayed choices."""
import json

import numpy as np
import torch
from torch import nn
from .stage import CACHE, HERE, SEED, CUT, load


class NumericTaste(nn.Module):
    def __init__(self, context_width, with_buyer):
        super().__init__()
        self.with_buyer = with_buyer
        self.context = nn.Sequential(nn.Linear(context_width,64),nn.SiLU(),nn.Linear(64,30))
        if with_buyer:
            self.buyer = nn.Sequential(nn.Linear(128+context_width,96),nn.SiLU(),
                                       nn.Linear(96,64),nn.SiLU(),nn.Linear(64,30))
        self.seat = nn.Parameter(torch.zeros(3))

    def weights(self, context, user):
        value = self.context(context)
        if self.with_buyer:
            value = value + self.buyer(torch.cat((context,user),dim=-1))
        return value

    @staticmethod
    def basis(x):
        v = 2*x-1
        return torch.cat([v,v*v,torch.stack([v[...,i]*v[...,j] for i in range(5) for j in range(i)],dim=-1)],dim=-1)

    def forward(self, context, user, candidates):
        return (self.basis(candidates)*self.weights(context,user)[:,None,:]).sum(-1) + self.seat


def tensor(data):
    return torch.from_numpy(np.asarray(data).copy()).to(torch.float32)


def draw_donors(bank, cells, users, seed, count):
    rng = np.random.default_rng(seed)
    out = np.empty((len(cells),count),dtype="i4")
    for c in np.unique(cells):
        ix = np.flatnonzero(cells==c)
        pool = np.flatnonzero(bank["cell"]==c)
        if len(pool)<count+1:
            pool = np.flatnonzero(bank["cell"]//4==c//4)
        if len(pool)<count+1:
            pool = np.arange(len(bank["uid"]))
        sample = rng.choice(pool,(len(ix),count))
        invalid = bank["uid"][sample]==users[ix,None]
        while invalid.any():
            sample[invalid]=rng.choice(pool,invalid.sum())
            invalid=bank["uid"][sample]==users[ix,None]
        out[ix]=sample
    return out


def assess_source(logits,labels):
    rank_loss = torch.nn.functional.cross_entropy(logits,labels).item()
    return dict(accuracy=(logits.argmax(1)==labels).float().mean().item(),log_loss=rank_loss,count=len(labels))


def main():
    torch.set_num_threads(3)
    keys=("context","user","candidates","label","time","cell","uid")
    d={k:load(CACHE,k) for k in keys}
    nt=int((d["time"]<CUT).sum())
    assert np.all(d["time"][:nt]<CUT) and np.all(d["time"][nt:]>=CUT)
    ctx=tensor(d["context"])
    usr=tensor(d["user"])/16
    x=tensor(d["candidates"])
    y=torch.from_numpy(d["label"].astype("i8"))
    bank={k:d[k][:nt] for k in ("cell","uid")}
    donors=draw_donors(bank,d["cell"][nt:],d["uid"][nt:],SEED+3,1)[:,0]
    result={}
    for tag in ("menu","personal"):
        torch.manual_seed(SEED)
        m=NumericTaste(ctx.shape[1],tag=="personal")
        opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.002)
        gen=torch.Generator().manual_seed(SEED)
        trace=[]
        for epoch in range(6):
            if epoch==4:
                for group in opt.param_groups:
                    group["lr"]=.0004
            order=torch.randperm(nt,generator=gen)
            losses=[]
            for batch in order.split(1536):
                opt.zero_grad(set_to_none=True)
                score=m(ctx[batch],usr[batch],x[batch])
                loss=nn.functional.cross_entropy(score,y[batch])
                loss.backward()
                opt.step()
                losses.append(loss.item())
            trace.append(float(np.mean(losses)))
        m.eval()
        with torch.inference_mode():
            ix=torch.arange(nt,len(y))
            real=torch.cat([m(ctx[a],usr[a],x[a]) for a in ix.split(3000)])
            sham=torch.cat([m(ctx[a],usr[donors[a-nt]],x[a]) for a in ix.split(3000)])
            unbiased=real-m.seat
            result[tag]=dict(real=assess_source(real,y[nt:]),owner_sham=assess_source(sham,y[nt:]),
                             removing_seat_bias=assess_source(unbiased,y[nt:]),training_logloss=trace,
                             seat=m.seat.tolist())
        torch.save(m.state_dict(),CACHE/(tag+".pt"))
        print(tag,result[tag],flush=True)
    (HERE/"training.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
