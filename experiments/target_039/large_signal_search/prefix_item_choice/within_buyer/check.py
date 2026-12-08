"""Validate pairs against source histories and evaluate frozen neural encoders on independent buyers."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .. import audit
from ..model import Sequence
from .build import HERE, OUT, ROOT, NAMES, read

RNG=np.random.default_rng(160154)


def raw_checks():
    all_tasks={}
    all_rows=[]
    for split in ("train","hold"):
        t=np.load(OUT/f"{split}-tasks.npy",mmap_mode="r")
        slots=np.load(OUT/f"{split}-later-slots.npy",mmap_mode="r")
        k=RNG.choice(len(t),256,replace=False)
        all_tasks[split]=(t[k],slots[k])
        all_rows.append(t[k,0])
    organic=read("organic-feed"); owners=np.unique(np.concatenate(all_rows))
    z=audit.subset_df(audit.FILES,organic[owners],["feed_id","user_id",*audit.H])
    rows={a["feed_id"]:a for a in z.iter_rows(named=True)}
    ids=read("train-items"); raw_sid=np.load("/tmp/avito-revisit-duels/rq-train.npy",mmap_mode="r")
    out={}
    for split,(tasks,slots) in all_tasks.items():
        c=Counter()
        for t,loc in zip(tasks,slots):
            row=rows[organic[t[0]]]
            assert row["user_id"]>0
            events=audit.raw_events(row); cut=t[1]; earlier=events[cut]
            assert earlier[0]==ids[t[2]]
            past={ev[0] for ev in events[cut+1:32]}
            assert earlier[0] not in past
            c["sampled_decisions"]+=1
            for k,slot in enumerate(loc):
                if slot<0:
                    assert t[3+k]==0
                    continue
                assert 1<=cut-slot<=12
                later=events[slot]
                assert ids[t[3+k]]==later[0]!=earlier[0]
                assert later[0] not in past
                assert all(e[0]!=later[0] for e in events[slot+1:cut])
                assert later[3:5]==earlier[3:5]
                if k<2:
                    d=1 if k==0 else 64
                    assert later[2]==earlier[2] and raw_sid[later[1]]//d==raw_sid[earlier[1]]//d
                c["verified_"+NAMES[k]]+=1
        out[split]=dict(c)
    return out


def picked_pairs(t):
    owners=set()
    rows=[];kinds=[]
    for j in range(3):
        valid=np.flatnonzero(t[:,3+j]>0)
        RNG.shuffle(valid)
        n=0
        for p in valid:
            u=t[p,0]
            if u in owners: continue
            owners.add(u)
            rows.append(p); kinds.append(j); n+=1
            if n==5000: break
    return t[rows], np.array(kinds)


@torch.inference_mode()
def frozen():
    tasks=np.load(OUT/"hold-tasks.npy",mmap_mode="r")
    data,k=picked_pairs(tasks)
    owner,cut,a=data[:,0],data[:,1],data[:,2]
    b=data[np.arange(len(data)),3+k]
    assert len(np.unique(owner))==len(owner)
    hist=read("organic-history")[owner]
    terms=np.unique(np.r_[0,hist.ravel(),a,b])
    def remap(values):
        return torch.as_tensor(np.searchsorted(terms,values),dtype=torch.long)
    bank=(torch.from_numpy(read("train-vectors")[terms]),torch.from_numpy(read("train-codes")[terms]))
    frame={key:torch.from_numpy(read("organic-"+key)[owner]) for key in ("cat","type","source")}
    rprio=np.random.default_rng(93727).random(read("organic-history").shape,dtype=np.float32)[owner]
    frame.update(history=remap(hist),random=torch.from_numpy(rprio))
    a,b=remap(a),remap(b)
    torch.set_num_threads(2)
    owner_local=torch.arange(len(data))
    cut=torch.as_tensor(cut,dtype=torch.long)
    models={}
    for name in ("ordered","shuffled"):
        net=Sequence().eval()
        net.load_state_dict(torch.load(ROOT/f"organic-{name}.pt",weights_only=True,map_location="cpu"))
        models[name]=net
    all_scores={}
    for name,net,shuffle in (("ordered",models["ordered"],False),("shuffled",models["shuffled"],True),
                             ("ordered_with_perturbed_order",models["ordered"],True)):
        scores=[]
        for group in owner_local.split(128):
            q=net.state(group,cut[group],frame,bank,shuffle)
            scores.append((net.similarity(q,net.target(a[group],bank))-net.similarity(q,net.target(b[group],bank))).numpy())
        all_scores[name]=np.concatenate(scores)
    out={}
    for j,kind in enumerate(NAMES):
        keep=k==j
        d={m:x[keep] for m,x in all_scores.items()}
        agree=lambda x:(x>0)+.5*(x==0)
        info={m:dict(accuracy=float(np.mean(agree(x))),pairs=int(len(x)),
            logloss=float(np.mean(np.logaddexp(0.,-x)))) for m,x in d.items()}
        true=agree(d["ordered"]);control=agree(d["shuffled"]); dd=true-control
        info["ordered_minus_shuffled"]=dict(delta=float(dd.mean()),improved=int((dd>0).sum()),
                spoiled=int((dd<0).sum()),unchanged=int((dd==0).sum()))
        out[kind]=info
    return out


def main():
    out={"raw_histories":raw_checks(),"frozen_organic_disjoint_buyers":frozen()}
    (HERE/"checks.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__": main()
