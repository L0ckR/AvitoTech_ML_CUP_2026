"""Train the paired subspace and random-control residuals on full historical choice sets."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.nn import functional as F

from ...choice_expert.run import CUT,WORK as CHOICE,Data,forward,ChoiceExpert,RAW_TRAIN,RAW_VAL
from .model import SpaceChoice

HERE=Path(__file__).resolve().parent
WORK=Path("/tmp/avito-neural-spaces")
BASIS=Path("/tmp/avito-f2-entity/basis.npz")
SEED=202611204
EPOCHS=3
BATCH=768


def tensors(data,device):
    keys=["user","cand_idx","hist_idx","cat","hcat","htype","hsource","mask"]
    return {k:torch.from_numpy(data.d[k]).to(device) for k in keys if k in data.d}


def inputs(d,emb,b,cand):
    return (d["user"][b],emb[d["cand_idx"][cand].long()],emb[d["hist_idx"][b].long()],d["cat"][cand].long(),
            d["hcat"][b].long(),d["htype"][b].long(),d["hsource"][b].long())


def freeze_base(data,device,path):
    base=ChoiceExpert().to(device).eval()
    base.load_state_dict(torch.load(CHOICE/"expert-42.pt",weights_only=True,map_location=device))
    if path.exists():
        return torch.from_numpy(np.load(path)).to(device)
    score=[]
    with torch.inference_mode():
        for left in range(0,len(data.d["feed"]),1024):
            obs=np.arange(left,min(left+1024,len(data.d["feed"])))
            _,_,_,_,intr,personal,nuisance,_=forward(base,data,obs)
            score.append((intr+personal+nuisance).cpu().numpy())
    all_scores=np.concatenate(score)
    assert all_scores.shape==data.d["target"].shape and np.isfinite(all_scores).all()
    np.save(path,all_scores)
    return torch.from_numpy(all_scores).to(device)


def production(m,d,emb,held,base):
    m.eval(); sums=np.zeros(2)
    with torch.inference_mode():
        for b in held.split(BATCH):
            logits=(base[b]+m(*inputs(d,emb,b,b))).masked_fill(~d["mask"][b].bool(),-10000)
            sums += [-torch.log_softmax(logits,dim=-1)[:,0].sum().item(),(logits.argmax(1)==0).sum().item()]
    return (sums/len(held)).tolist()


def train(device,smoke=False):
    WORK.mkdir(exist_ok=True)
    data=Data(CHOICE/"train.npz",RAW_TRAIN,device)
    d=tensors(data,device)
    train=np.flatnonzero(data.d["timestamp"]<CUT)
    assert len(train)==667555
    users=np.unique(data.d["uid"][train])
    pool=np.flatnonzero((data.d["timestamp"]>=CUT)&(data.d["uid"]>0)&~np.isin(data.d["uid"],users))
    rng=np.random.default_rng(SEED)
    hold=rng.choice(pool,8192,replace=False)
    if smoke: train=train[:1536]; hold=hold[:32]
    held=torch.tensor(hold,device=device)
    if smoke:
        base=torch.zeros((len(data.d["feed"]),8),device=device)
    else:
        base=freeze_base(data,device,WORK/"frozen-42-source-logits.npy")
    with np.load(BASIS) as spaces:
        models={}
        for name,key in (("f2","U"),("random","R")):
            torch.manual_seed(SEED)
            models[name]=SpaceChoice(spaces[key]).to(device)
    assert sum(p.numel() for p in models["f2"].parameters())==sum(p.numel() for p in models["random"].parameters())
    a=inputs(d,data.embed,held[:4],held[:4])
    for m in models.values(): assert torch.count_nonzero(m(*a))==0
    n_epochs=1 if smoke else EPOCHS
    steps_per=math.ceil(len(train)/BATCH)
    opts={k:torch.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.005) for k,m in models.items()}
    sched={k:torch.optim.lr_scheduler.CosineAnnealingLR(v,T_max=n_epochs*steps_per,eta_min=.00006) for k,v in opts.items()}
    report=dict(fit_feeds=len(train),hold_feeds=len(held),epochs=n_epochs,batch=BATCH,steps_per_epoch=steps_per,
                common_seed=SEED,gpu=torch.cuda.get_device_name() if device.type=="cuda" else None,parameters=sum(p.numel() for p in models["f2"].parameters()),history=32,
                columns=[22,106],initial_held_nll_accuracy=production(models["f2"],d,data.embed,held,base),per_epoch={})
    for epoch in range(n_epochs):
        order=torch.from_numpy(rng.permutation(train)).to(device)
        for m in models.values(): m.train()
        total={name:0. for name in models}; start=time.monotonic()
        for b in order.split(BATCH):
            args=inputs(d,data.embed,b,b); valid=d["mask"][b].bool()
            for name,m in models.items():
                corr=m(*args)
                score=(base[b]+corr).masked_fill(~valid,-10000.)
                loss=-torch.log_softmax(score,dim=1)[:,0].mean()+.002*(corr.square().masked_fill(~valid,0).sum()/valid.sum())
                opts[name].zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),2.0);opts[name].step();sched[name].step()
                total[name]+=loss.item()*len(b)
        report["per_epoch"][str(epoch+1)]={n:dict(mean_training_loss=total[n]/len(train),held_nll_accuracy=production(m,d,data.embed,held,base)) for n,m in models.items()}
        print("Completed epoch",epoch+1,report["per_epoch"][str(epoch+1)],"seconds",round(time.monotonic()-start,1),flush=True)
    if not smoke:
        for n,m in models.items(): torch.save(m.state_dict(),WORK/f"{n}.pt")
        (HERE/"training.json").write_text(json.dumps(report,indent=2)+"\n")
    return models


def export(models,device):
    data=Data(CHOICE/"val.npz",RAW_VAL,device)
    d=tensors(data,device)
    offsets=data.d["offset"].astype(int)
    n=np.diff(offsets); old=data.d
    scores={k:np.empty(len(old["item"]),np.float32) for k in models}
    order=np.argsort(n,kind="stable")
    with torch.inference_mode():
        for l in range(0,len(order),64):
            ix=order[l:l+64]
            cols=np.arange(n[ix].max())
            active=cols[None,:]<n[ix,None]
            idx=np.where(active,offsets[ix,None]+cols,0)
            b=torch.tensor(ix,device=device)
            rows=torch.tensor(idx,device=device)
            args=inputs(d,data.embed,b,rows)
            for name,m in models.items():
                m.eval();scores[name][idx[active]]=m(*args).cpu().numpy()[active]
    out=pl.DataFrame({"feed_id":np.repeat(old["feed"],n),"item_id":old["item"],"target":old["target"],**scores})
    assert len(out)==1389971 and all(out[k].is_finite().all() for k in scores)
    out.write_parquet(WORK/"validation.parquet")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--device",default="cuda",choices=("cpu","cuda"));p.add_argument("--smoke",action="store_true")
    args=p.parse_args();d=torch.device(args.device)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=True
    models=train(d,args.smoke)
    if not args.smoke:export(models,d)
