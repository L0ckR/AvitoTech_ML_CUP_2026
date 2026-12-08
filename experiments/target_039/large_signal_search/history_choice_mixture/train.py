"""Stream matched models over real menus. No item IDs or ranks of displayed positions at inference."""
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .model import Choice,batch
from ..sequential_transducer.data import Shard,parts,vectors
from ..sequential_transducer.batches import batches
from ..retrieved_history_ranker import domain


HERE=Path(__file__).resolve().parent
WORK=Path("/tmp/avito-history-choice-mixture")
STAGES=(8,128)
ARMS=("conditional","pooled")
SEED=42


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def store(path,value):
    with NamedTemporaryFile(dir=path.parent,delete=False) as temp:
        name=temp.name
    try:
        torch.save(value,name)
        os.replace(name,path)
    finally:
        Path(name).unlink(missing_ok=True)


def roster(s,excluded):
    p=domain.exploration(s)
    mask=~np.isin(s.uid,excluded)
    rng=np.random.default_rng(50100+s.part)
    priority=np.flatnonzero(mask & (p>=.5))
    chosen=rng.choice(priority,min(400,len(priority)),replace=False)
    mask[chosen]=False
    available=np.flatnonzero(mask)
    more=rng.choice(available,min(800-len(chosen),len(available)),replace=False)
    rows=np.sort(np.r_[chosen,more])
    return rows,p


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    WORK.mkdir(exist_ok=True)
    with (WORK/"train.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train()


def train():
    rng=np.random.default_rng(20261121)
    chosen=rng.choice(parts("train"),64,replace=False)
    plan=np.r_[chosen,rng.permutation(chosen)]
    excluded=np.unique(np.concatenate([Shard(k,p).uid for k in ("val","test") for p in parts(k)]))
    excluded=excluded[excluded>0]
    recipe=dict(seed=SEED,plan=plan.tolist(),protocol=sha(HERE/"protocol.md"),model=sha(HERE/"model.py"),
                trainer=sha(Path(__file__)),policy=domain.calibration()[1],
                excluded_sha=hashlib.sha256(excluded.tobytes()).hexdigest())
    bank=vectors("train")
    torch.manual_seed(SEED)
    first=Choice(True)
    second=copy.deepcopy(first)
    second.separate=False
    nets=(first,second)
    opts=[torch.optim.AdamW(n.parameters(),lr=.001,weight_decay=.01) for n in nets]
    records=[]
    resume=WORK/"resume.pt"
    def inference_state():
        return dict(recipe=recipe, arms={k:n.state_dict() for k,n in zip(ARMS,nets,strict=True)},records=records)
    if resume.exists():
        saved=torch.load(resume,map_location="cpu",weights_only=True)
        if saved["recipe"]!=recipe:
            raise ValueError("Source schedule, code or customer exclusions changed")
        records=saved["records"]
        for key,n,o in zip(ARMS,nets,opts,strict=True):
            n.load_state_dict(saved["arms"][key],strict=True)
            o.load_state_dict(saved["optimizer"][key])
        if saved["index"]!=len(records):
            raise ValueError("Incomplete resume")
    if len(records) in STAGES and not (WORK/f"{len(records)}.pt").exists():
        store(WORK/f"{len(records)}.pt",inference_state())
    for j in range(len(records),len(plan)):
        s=Shard("train",int(plan[j]))
        ids,p=roster(s,excluded)
        order=np.random.default_rng(50100+j)
        totals=np.zeros(2)
        nrows=updates=0
        for selected in batches(s,ids,32,order,True):
            b=batch(s,selected,bank)
            positive=b["target"].clamp_min(0).float()
            count=positive.sum(1)
            if not (count>0).all():
                raise ValueError("The source contained a feed without a positive")
            for a,(model,opt) in enumerate(zip(nets,opts,strict=True)):
                pred=model(b,production=True)
                loss=-(pred.log_softmax(1)*positive).sum(1)/count
                opt.zero_grad(set_to_none=True)
                loss.mean().backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                totals[a]+=float(loss.detach().sum())
            nrows+=len(selected)
            updates+=1
        if nrows!=len(ids):
            raise ValueError("Not every selected feed was visited")
        records.append(dict(part=s.part,feeds=nrows,candidates=int(s.size[ids].sum()),updates=updates,
                       feed_sha=hashlib.sha256(s.feed[ids].tobytes()).hexdigest(),high_proxy=int((p[ids]>=.5).sum()),
                       loss=(totals/nrows).tolist()))
        state=inference_state()
        store(resume,dict(**state,index=j+1,optimizer={k:o.state_dict() for k,o in zip(ARMS,opts,strict=True)}))
        if j+1 in STAGES:
            store(WORK/f"{j+1}.pt",state)
        if j==0 or (j+1)%4==0:
            print("Source shard",j+1,records[-1],flush=True)
    (HERE/"fit.json").write_text(json.dumps(dict(recipe=recipe,stages={k:sha(WORK/f"{k}.pt") for k in STAGES},
        feeds_per_pass=sum(r["feeds"] for r in records[:64]),total_updates=sum(r["updates"] for r in records),
        candidates_per_pass=sum(r["candidates"] for r in records[:64]),
        parameters=sum(p.numel() for p in nets[0].parameters())),indent=2)+"\n")


if __name__=="__main__":
    main()
