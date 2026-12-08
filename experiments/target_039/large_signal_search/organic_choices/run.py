"""Compare chronological organic pair matching against random correspondence in matching pools."""
import json
from pathlib import Path
import time
import numpy as np
import polars as pl
import torch
from torch.nn import functional as F

from .model import OrganicMatcher
from ..market.graph import RAW_TRAIN,RAW_VAL,embeddings
from ..choice_expert.run import WORK as CHOICE


HERE=Path(__file__).resolve().parent
WORK=Path("/tmp/avito-organic-hard-choice")


def table_and_remap(source,*indices):
    union=np.unique(np.concatenate([v.ravel() for v in indices]))
    union=union[union>=0]
    index=np.zeros(int(union.max())+2,np.int32)
    index[union+1]=np.arange(1,len(union)+1,dtype=np.int32)
    remapped=[index[v+1] for v in indices]
    vectors=np.empty((1+len(union),128),np.int8)
    vectors[0]=0
    raw=embeddings(source)
    for a in range(0,len(union),100000):
        ix=union[a:a+100000]
        vectors[1+a:1+a+len(ix)]=raw[ix]
    print("Prepared",len(union),"item vectors",flush=True)
    return torch.from_numpy(vectors),remapped


def paired_batch(d,vectors,indices,device):
    a,b=d["a"][indices],d["b"][indices]
    rows=np.r_[a,b]
    neg=np.r_[b,a]
    def x(k):
        return torch.from_numpy(d[k][rows]).to(device).long()
    cat=x("context_cat"); valid=cat>=0
    hv=vectors[torch.from_numpy(d["context_idx"][rows]).long()].to(device)
    ids=np.column_stack((d["item_idx"][rows],d["item_idx"][neg]))
    candidates=vectors[torch.from_numpy(ids).long()].to(device)
    cats=np.column_stack((d["cat"][rows],d["cat"][neg]))
    return (hv,cat.clamp_min(0),x("context_type").clamp_min(0),x("context_source").clamp_min(0),valid),candidates,torch.as_tensor(cats,device=device).long()


def margin(s):
    per_person=s[:,0]-s[:,1]
    left,right=per_person.chunk(2)
    return .5*(left+right)


def main():
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    with np.load(WORK/"train.npz") as pack:
        d={k:pack[k] for k in pack.files}
    assert np.all(d["uid"][d["a"]]!=d["uid"][d["b"]])
    assert np.all(d["cat"][d["a"]]==d["cat"][d["b"]]) and np.all(d["group"][d["a"]]==d["group"][d["b"]])
    export(train(d,device,WORK,HERE),device)


def train(d,device,work,here):
    vectors,(d["item_idx"],d["context_idx"])=table_and_remap(RAW_TRAIN,d["item_idx"],d["context_idx"])
    train=np.flatnonzero(~d["held"].astype(bool))
    held=np.flatnonzero(d["held"])
    rng=np.random.default_rng(7826)
    held=rng.choice(held,min(len(held),32768),replace=False)
    models={}
    for arm in ("real","shuffled"):
        torch.manual_seed(7826)
        models[arm]=OrganicMatcher().to(device)
    opts={k:torch.optim.AdamW(m.parameters(),lr=.0012,weight_decay=.008) for k,m in models.items()}
    # Freeze a randomly swapped correspondence once, rather than injecting new labels each epoch.
    signs=rng.choice(np.array([-1.,1.],np.float32),len(d["a"]))
    record={"train_pairs":len(train),"held_pairs_scored":len(held),"device":str(device),"epochs":[]}
    for epoch in range(3):
        start=time.monotonic()
        indices=rng.permutation(train)
        for m in models.values(): m.train()
        for l in range(0,len(indices),512):
            sel=indices[l:l+512]
            context,items,cats=paired_batch(d,vectors,sel,device)
            cpu=torch.random.get_rng_state()
            gpu=torch.cuda.get_rng_state() if device.type=="cuda" else None
            for k,m in models.items():
                torch.random.set_rng_state(cpu)
                if gpu is not None: torch.cuda.set_rng_state(gpu)
                delta=margin(m(m.history(*context),items,cats))
                if k=="shuffled": delta=delta*torch.as_tensor(signs[sel],device=device)
                loss=F.softplus(-delta).mean()
                opts[k].zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
                opts[k].step()
        for opt in opts.values():
            for g in opt.param_groups: g["lr"]*=.6
        stats={"real":[],"shuffled":[],"raw_max":[]}
        with torch.inference_mode():
            for m in models.values(): m.eval()
            for l in range(0,len(held),512):
                ctx,item,cat=paired_batch(d,vectors,held[l:l+512],device)
                scores=F.normalize(item.float(),dim=-1)@F.normalize(ctx[0].float(),dim=-1).transpose(1,2)
                raw=4*scores.masked_fill(~ctx[-1][:,None,:],-1.).amax(-1)
                for k,s in [("raw_max",raw)]+[(k,m(m.history(*ctx),item,cat)) for k,m in models.items()]:
                    diff=margin(s)
                    stats[k].append(torch.stack(((diff>0).float(),F.softplus(-diff)),dim=1).cpu().numpy())
        result={k:np.vstack(v).mean(0,dtype=float).tolist() for k,v in stats.items()}
        record["epochs"].append(result)
        print("Organic epoch",epoch+1,"seconds",time.monotonic()-start,result,flush=True)
    for k,m in models.items():
        torch.save(m.state_dict(),work/f"matcher-{k}.pt")
    (here/"training.json").write_text(json.dumps(record,indent=2)+"\n")
    return models


def export(models,device):
    with np.load(CHOICE/"val.npz") as p:
        d={k:p[k] for k in ("hist_idx","hcat","htype","hsource","cand_idx","cat","offset","item","target","feed")}
    for k in ("hist_idx","hcat","htype","hsource"): d[k]=d[k][:,:16]
    vectors,(qidx,hidx)=table_and_remap(RAW_VAL,d["cand_idx"],d["hist_idx"])
    off=d["offset"]; n=np.diff(off); ordered=np.argsort(n)
    arrays={k:np.empty(len(qidx),np.float32) for k in (*models,"raw")}
    with torch.inference_mode():
        for a in range(0,len(n),48):
            rows=ordered[a:a+48]; pos=np.arange(n[rows].max()); active=pos<n[rows,None]
            ix=np.where(active,off[rows,None]+pos,0)
            hv=vectors[torch.from_numpy(hidx[rows]).long()].to(device)
            qv=vectors[torch.from_numpy(qidx[ix]).long()].to(device)
            cat=torch.as_tensor(d["cat"][ix],device=device).long()
            hc,ht,hs=[torch.as_tensor(d[k][rows],device=device).long() for k in ("hcat","htype","hsource")]
            valid=hc>=0
            context=(hv,hc.clamp_min(0),ht.clamp_min(0),hs.clamp_min(0),valid)
            raw=F.normalize(qv.float(),dim=-1)@F.normalize(hv.float(),dim=-1).transpose(1,2)
            outputs={"raw":4*raw.masked_fill(~valid[:,None,:],-1.).amax(-1),
                     **{k:m(m.history(*context),qv,cat) for k,m in models.items()}}
            for k,scores in outputs.items():
                arrays[k][ix[active]]=scores.cpu().numpy()[active]
    assert all(np.isfinite(x).all() for x in arrays.values())
    pl.DataFrame({"feed_id":np.repeat(d["feed"],n),"item_id":d["item"],"target":d["target"],**arrays}).write_parquet(WORK/"predictions.parquet")
    print("Scored val",len(qidx),flush=True)


if __name__=="__main__":
    main()
