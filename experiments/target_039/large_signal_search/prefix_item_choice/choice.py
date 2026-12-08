"""Transfer next-item preferences to observed production and randomized slate decisions."""
import argparse
import hashlib
import json
import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .data import WORK,HERE,SUP
from .model import Sequence, DIM, bank_data, history_data, tensor_file
from ..full_list_sampling.train import weights_for
from ..full_list_sampling.data import WORK as PAIRS
from ..organic_choices.evaluate import baselines
from ..choice_expert.evaluate import components

ARMS=("ordered","shuffled","scratch")
BATCH=512
EPOCHS=2


class Ranker(nn.Module):
    def __init__(self, mean, dev):
        super().__init__()
        self.sequence=Sequence()
        self.register_buffer("mean",mean)
        self.register_buffer("dev",dev)
        self.categories=nn.Embedding(131,6)
        self.intrinsic=nn.Sequential(nn.Linear(60+18+DIM,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,2))
        self.position=nn.Embedding(1200,1)
        nn.init.zeros_(self.position.weight)

    def scores(self, q, cols, ix, bank):
        v=self.sequence.target(ix.long(),bank)
        num=((cols.float()-self.mean)/self.dev).clamp(-10,10)
        c=self.categories((cols[...,[5,36,37]].long()+1).clamp(0,130)).flatten(-2)
        both=self.intrinsic(torch.cat((num,c,v),dim=-1)).float()
        preference=self.sequence.similarity(q,v)
        personal=F.softplus(both[...,1])*preference
        return both[...,0]+personal,personal,preference


def dataset(part, bank):
    path=SUP/part
    data={k:tensor_file(path/(k+".npy")) for k in ("base","target","pos")}
    data["pos"]=data["pos"].to(torch.int16)
    data["candidate"]=tensor_file(WORK/f"{part}-candidate.npy")
    data["hist"]=history_data(part)
    size=np.load(path/"size.npy")
    offsets=np.r_[0,size.cumsum()]
    data["size"]=size;data["offset"]=offsets
    data["owner"]=torch.from_numpy(np.repeat(np.arange(len(size),dtype="i4"),size)).cuda()
    data["bank"]=bank
    if part=="source":
        ix=offsets[:-1,None]+np.arange(8)
        valid=np.arange(8)<size[:,None]
        data["rows"]=torch.from_numpy(np.where(valid,ix,-1).astype("i4")).cuda()
        ts=np.load(path/"timestamp.npy");cut=int(np.quantile(ts,.9,method="lower"))
        data["fit"]=np.flatnonzero(ts<=cut);data["hold"]=np.flatnonzero(ts>cut)
        sample=data["base"][data["rows"][data["fit"][::89]].flatten().clamp_min(0).long()].float()
        data["mean"]=sample.mean(0);data["dev"]=sample.std(0).clamp_min(.001)
        feeds=np.load(path/"feed.npy")
        s=[];n=[]
        for partname in ("old","added"):
            with np.load(PAIRS/(partname+".npz")) as z: s.append(z["feed"]);n.append(z["neg"])
        f=np.concatenate(s);n=np.concatenate(n);args=np.argsort(f);at=args[np.searchsorted(f[args],feeds)]
        assert np.array_equal(f[at],feeds) and np.array_equal(np.minimum(7,n[at])+1,size)
        data["neg"]=torch.from_numpy(n[at].astype("f4")).cuda()
        labels=np.load(path/"target.npy")
        assert labels[offsets[:-1]].sum()==len(size) and labels.sum()==len(size)
    return data


def state(net, owners, d, arm):
    return net.sequence.state(owners,torch.full_like(owners,-1),d["hist"],d["bank"],arm=="shuffled")


def batch_scores(net, owners, rows, d, arm):
    q=state(net,owners,d,arm)
    ix=rows.clamp_min(0)
    return net.scores(q[:,None,:],d["base"][ix],d["candidate"][ix],d["bank"])


@torch.inference_mode()
def save_scores(net,d,arm,prefix):
    net.eval()
    states=[]
    for a in range(0,len(d["size"]),512):
        q=torch.arange(a,min(a+512,len(d["size"])),device="cuda")
        with torch.autocast("cuda",dtype=torch.bfloat16):
            states.append(state(net,q,d,arm))
    states=torch.cat(states)
    chunks=[]
    for a in range(0,len(d["candidate"]),8192):
        sl=slice(a,a+8192)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            cols=net.scores(states[d["owner"][sl].long()],d["base"][sl],d["candidate"][sl],d["bank"])
        chunks.append(torch.stack(cols,dim=-1).cpu().numpy())
    result=np.vstack(chunks)
    assert np.isfinite(result).all()
    np.save(WORK/f"{prefix}-{arm}-val.npy",result)


@torch.inference_mode()
def source_eval(net, d, arm):
    net.eval()
    cnt=np.zeros(3);hits=np.zeros(3)
    ranks=[]
    for a in range(0,len(d["hold"]),512):
        q=torch.as_tensor(d["hold"][a:a+512],device="cuda");rows=d["rows"][q].long()
        with torch.autocast("cuda",dtype=torch.bfloat16):
            score,_,_=batch_scores(net,q,rows,d,arm)
        pos=score[:,:1];neg=score[:,1:];correct=(pos>neg).float()+.5*(pos==neg)
        cand=d["candidate"][rows.clamp_min(0)].long()
        code=d["bank"][1][cand].long()-1
        valid=rows[:,1:]>=0
        for k,ok in enumerate((valid,valid&(code[:,1:]//64==code[:,:1]//64)&(code[:,:1]>=0),
                              valid&(code[:,1:]==code[:,:1])&(code[:,:1]>=0))):
            cnt[k]+=ok.sum().item();hits[k]+=(ok*correct).sum().item()
        rank=1+(valid&(neg>=pos)).sum(1)
        ranks.append((1/torch.log2(1+rank.float())).cpu().numpy())
    return dict(sampled_ndcg=float(np.concatenate(ranks).mean()),comparisons=cnt.astype(int).tolist(),
                accuracy=(hits/cnt).tolist())


def fit(net,d,val,arm,pretrained=None):
    trained=arm!="scratch"
    if trained:
        checkpoint = pretrained if pretrained is not None else WORK/f"organic-{arm}.pt"
        net.sequence.load_state_dict(torch.load(checkpoint,map_location="cuda",weights_only=True))
        if pretrained is None:
            save_scores(net,val,arm,"organic")  # only the third, unscaled similarity is used for this phase
    groups=[{"params":net.sequence.parameters()},{"params":list(net.intrinsic.parameters())+list(net.categories.parameters())},
            {"params":net.position.parameters(),"weight_decay":0}]
    rates=(.00024,.001,.006)
    opt=torch.optim.AdamW(groups,weight_decay=.005,fused=True)
    total=EPOCHS*math.ceil(len(d["fit"])/BATCH);k=0;track=[]
    for epoch in range(EPOCHS):
        net.train()
        order=np.random.default_rng(30517+epoch).permutation(d["fit"]).astype("i4")
        for a in range(0,len(order),BATCH):
            q=torch.from_numpy(order[a:a+BATCH]).cuda().long();rows=d["rows"][q].long()
            r=.15+.85*(1+math.cos(math.pi*k/total))*.5
            for g,rate in zip(opt.param_groups,rates):g["lr"]=r*rate
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                scores,_,_=batch_scores(net,q,rows,d,arm)
                scores=scores+net.position(d["pos"][rows.clamp_min(0)].long()).squeeze(-1)
                w=weights_for(d["neg"][q],rows[:,1:]>=0,"importance")
                loss=(F.softplus(scores[:,1:]-scores[:,:1])*w).sum(1).mean()
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step();k+=1
        track.append(dict(order=hashlib.sha256(order.tobytes()).hexdigest(),last_loss=float(loss.detach())))
        print(arm,"choice epoch",epoch+1,track[-1]["last_loss"],flush=True)
    assert torch.isfinite(loss)
    held=source_eval(net,d,arm)
    save_scores(net,val,arm,"choice")
    torch.save(net.state_dict(),WORK/f"choice-{arm}.pt")
    return dict(steps=k,train_feeds=len(d["fit"]),hold_feeds=len(d["hold"]),epochs=track,held=held)


def randomized(net,val,arm):
    raw,fitmask,_,_,_=baselines()
    feed,uid,t=[raw[k].to_numpy() for k in ("feed_id","user_id","timestamp")]
    st,n=components(feed);np.testing.assert_array_equal(n,val["size"])
    np.testing.assert_array_equal(feed[st],np.load(SUP/"val/feed.npy"))
    cut=int(np.sort(t[st][fitmask[st]])[fitmask[st].sum()*2//3])
    old=fitmask&(t>=cut)
    select=fitmask&(t<cut)&~np.isin(uid,uid[old&(uid>0)])
    feeds=np.flatnonzero(select[st])
    assert len(feeds)==5006 and old[st].sum()==2524
    opt=torch.optim.AdamW(net.parameters(),lr=.000075,weight_decay=.005,fused=True)
    updates=0
    for epoch in range(2):
        net.train()
        order=np.random.default_rng(7513+epoch).permutation(feeds)
        for a in range(0,len(order),64):
            owners=order[a:a+64];slots=np.arange(n[owners].max())
            valid=slots<n[owners,None];ix=st[owners,None]+np.where(valid,slots,0)
            q=torch.as_tensor(owners,device="cuda");rows=torch.as_tensor(ix,device="cuda");ok=torch.as_tensor(valid,device="cuda")
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                s,_,_=batch_scores(net,q,rows,val,arm)
                yy=val["target"][rows].float()*ok
                loss=-(s.masked_fill(~ok,-1e4).log_softmax(-1)*yy).sum(1).div(yy.sum(1)).mean()
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step();updates+=1
    assert torch.isfinite(loss)
    torch.save(net.state_dict(),WORK/f"adapt-{arm}.pt")
    save_scores(net,val,arm,"adapt")
    return dict(steps=updates,feeds=len(feeds),last_loss=float(loss.detach()),calibration_feeds=int(old[st].sum()))


def main(arms):
    torch.set_num_threads(2)
    source=dataset("source",bank_data("train"));val=dataset("val",bank_data("val"))
    for arm in arms:
        start=time.monotonic()
        torch.manual_seed(42);net=Ranker(source["mean"],source["dev"]).cuda()
        report=fit(net,source,val,arm)
        report["adapt"]=randomized(net,val,arm)
        report["seconds"]=time.monotonic()-start
        (HERE/f"choice-{arm}.json").write_text(json.dumps(report,indent=2)+"\n")
        print(arm,"complete",report["held"],flush=True)


if __name__=="__main__":
    arg=argparse.ArgumentParser();arg.add_argument("arms",nargs="+",choices=ARMS);main(arg.parse_args().arms)
