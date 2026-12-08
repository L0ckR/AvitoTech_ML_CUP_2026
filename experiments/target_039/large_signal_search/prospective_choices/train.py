"""Fit matched target-domain controls on anchor-only profiles and export whole-slate utilities."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

from ..market.graph import RAW_TRAIN,RAW_VAL,embeddings
from ..organic_choices.run import table_and_remap
from ..choice_expert.run import WORK as CHOICE
from experiments.neural_fulltrain_20261117.compare import digest

HERE=Path(__file__).resolve().parent
ARMS={"real":"future_idx","now":"now_idx","shuffled":"shuffled_idx"}
SEED=260321
EPOCHS=3


class ProspectModel(nn.Module):
    def __init__(self):
        super().__init__()
        def project():
            return nn.Sequential(nn.Linear(128,96),nn.LayerNorm(96),nn.GELU(),nn.Linear(96,64))
        self.item=project();self.user=project()
        self.cat=nn.Embedding(128,64);self.etype=nn.Embedding(128,64)
        self.source=nn.Embedding(128,64);self.age=nn.Embedding(32,64)
        self.key=nn.Linear(64,64);self.value=nn.Linear(64,64);self.query=nn.Linear(64,64)
        self.catalogue=nn.Sequential(nn.Linear(64,48),nn.LayerNorm(48),nn.GELU(),nn.Linear(48,1))
        self.personal=nn.Sequential(nn.Linear(64*2+8,96),nn.LayerNorm(96),nn.GELU(),
                                    nn.Dropout(.08),nn.Linear(96,48),nn.GELU(),nn.Linear(48,1))
        # The bias-free raw branch starts from the two directly observed semantic similarities.
        self.raw=nn.Parameter(torch.tensor([1.,1.,0.,0.,0.,0.,0.,0.]))

    def buyer(self,u,h,hcat,etype,source,valid):
        u=F.normalize(u.float(),dim=-1);h=F.normalize(h.float(),dim=-1)
        pos=torch.arange(h.shape[1],device=h.device)
        state=self.item(h*math.sqrt(128))+.25*(self.cat(hcat)+self.etype(etype)+self.source(source)+self.age(pos))
        return u,self.user(u*math.sqrt(128))*(u.abs().sum(-1,keepdim=True)>0),h,hcat,valid,self.key(state).unflatten(-1,(4,16)),self.value(state).unflatten(-1,(4,16))

    def items(self,v):
        v=F.normalize(v.float(),dim=-1)
        l=self.item(v*math.sqrt(128))
        return v,l,self.query(l).unflatten(-1,(4,16)),self.catalogue(l).squeeze(-1)

    def utility(self,b,item,cat):
        u,user,h,hcat,valid,key,value=b
        v,l,q,_=item
        sim=v@h.transpose(1,2)
        age=torch.arange(h.shape[1],device=h.device,dtype=sim.dtype)
        logit=torch.einsum("bckd,bhkd->bckh",q,key)*.25+3*sim[:,:,None,:]-.04*age
        mask=valid[:,None,:]; att=F.softmax(logit.masked_fill(~mask[:,:,None,:],-1e4),-1)*mask[:,:,None,:]
        z=torch.einsum("bckh,bhkd->bckd",att,value).flatten(2)
        same=mask&(hcat[:,None,:]==cat[:,:,None]); w=mask*torch.exp2(-age/6.)
        def best(x,m):
            return x.masked_fill(~m,-1.).amax(-1)*m.any(-1)
        r=torch.stack(((u[:,None,:]*v).sum(-1),best(sim,mask),best(sim[:,:,:5],mask[:,:,:5]),
              best(sim,same),(sim*w).sum(-1)/w.sum(-1).clamp_min(1),
              (sim*mask).sum(-1)/mask.sum(-1).clamp_min(1),(sim*same).sum(-1)/same.sum(-1).clamp_min(1),
              same.sum(-1)/mask.sum(-1).clamp_min(1)),dim=-1)
        return self.personal(torch.cat((l*user[:,None,:],l*z,r),-1)).squeeze(-1)+(r*self.raw).sum(-1)


def donor_indices(cat,ts,uid,rng):
    # One randomized cycle per category and two-day anchor window, with a common mapping for all arms.
    group=cat.astype("i8")+(ts.astype("i8")//172800)*256
    ix=np.argsort(group,kind="stable")
    partner=np.arange(len(cat))
    for block in np.split(ix,1+np.flatnonzero(np.diff(group[ix]))):
        if len(block)>1:
            perm=rng.permutation(block);partner[perm]=np.roll(perm,1)
    return partner,uid!=uid[partner]


def tensor(x,device):
    return torch.as_tensor(x,device=device)


def profile(d,sel,device,vectors):
    hi=tensor(d["hist_idx"][sel],device).long()
    hc,et,so=[tensor(d[k][sel],device).long() for k in ("hcat","htype","hsource")]
    return tensor(d["user"][sel],device),vectors[hi],hc.clamp_min(0),et.clamp_min(0),so.clamp_min(0),(hc>=0)&(hi>0)


def verify(d):
    n=len(d["uid"]); fit=~d["held"].astype(bool); hold=~fit
    assert fit.any() and hold.any() and d["hist_idx"].shape==(n,32) and d["negative_idx"].shape==(n,6) and d["user"].shape==(n,128)
    assert np.all(d["uid"]>0) and np.all(d["next_ts"]>d["ts"])
    assert d["next_ts"][fit].max()<d["ts"][hold].min()
    assert not np.intersect1d(d["uid"][fit],d["uid"][hold]).size
    assert not np.intersect1d(d["feed"][fit],d["feed"][hold]).size
    assert min(d[k].min() for k in ARMS.values())>=0 and np.isfinite(d["weight"]).all() and np.all(d["weight"]>0)
    ids,inv=np.unique(d["feed"],return_inverse=True)
    np.testing.assert_allclose(np.bincount(inv,weights=d["weight"]),1.,atol=2e-5,rtol=0)
    with np.load(CHOICE/"val.npz") as val:
        assert int(d["next_ts"].max())<int(val["timestamp"].min())
        assert not np.intersect1d(d["uid"],val["uid"]).size
    neg=d["negative_idx"].copy()
    # Keep identical alternatives in all three arms if a donor or chosen representation collides.
    valid=neg>=0
    for k in ARMS.values(): valid&=neg!=d[k][:,None]
    for j in range(1,neg.shape[1]): valid[:,j]&=~(neg[:,j:j+1]==neg[:,:j]).any(axis=1)
    d["negative_idx"]=np.where(valid,neg,-1).astype(np.int32)
    supported=valid.any(1)
    return fit&supported,hold&supported,{"input_rows":n,"dropped_no_common_negative":int((~supported).sum()),
        "fit_feeds":int(len(np.unique(d["feed"][fit&supported]))),"held_feeds":int(len(np.unique(d["feed"][hold&supported]))),
        "fit_rows":int((fit&supported).sum()),"held_rows":int((hold&supported).sum()),
        "fit_max_outcome_timestamp":int(d["next_ts"][fit].max()),"held_min_anchor_timestamp":int(d["ts"][hold].min())}


def masked_candidates(d,key,sel,device,vectors):
    ids=np.column_stack([d[key][sel],d["negative_idx"][sel]])
    t=tensor(ids,device).long()
    return vectors[t],t!=0,tensor(d["cat"][sel],device).long()[:,None].expand_as(t)


def source_check(models,vectors,d,sel,device):
    stat={k:{target:np.zeros(5) for target in ARMS} for k in models}
    # Report the same real future set for each model and transfer to the other two label domains.
    with torch.inference_mode():
        for model in models.values():model.eval()
        for start in range(0,len(sel),384):
            ids=sel[start:start+384]
            ctx=profile(d,ids,device,vectors)
            w=tensor(d["weight"][ids],device)
            for k,model in models.items():
                buyer=model.buyer(*ctx)
                for tag,field in ARMS.items():
                    v,mask,cats=masked_candidates(d,field,ids,device,vectors)
                    item=model.items(v); pers=model.utility(buyer,item,cats)
                    measures=[]
                    for s in (pers,pers+item[-1]):
                        s=s.masked_fill(~mask,-1e4)
                        measures.extend([(s[:,0]>s[:,1:].amax(1)).float(),-F.log_softmax(s,1)[:,0]])
                    stat[k][tag]+=torch.stack([w.sum(),*[(w*m).sum() for m in measures]]).cpu().numpy()
    return {k:{tag:(x[1:]/x[0]).tolist() for tag,x in splits.items()} for k,splits in stat.items()}


def future_assignment(models,vectors,d,held,device):
    # Test whether a model knows which of two real future purchases belongs to which anchor.
    donor,keep=donor_indices(d["cat"][held],d["ts"][held],d["uid"][held],np.random.default_rng(SEED+1))
    keep&=d["future_idx"][held]!=d["future_idx"][held[donor]]
    left=held[keep];right=held[donor[keep]]
    acc={k:np.zeros(3) for k in models}
    with torch.inference_mode():
        for a in range(0,len(left),384):
            b=left[a:a+384];c=right[a:a+384]
            bv=profile(d,b,device,vectors);cv=profile(d,c,device,vectors)
            ids=np.column_stack([d["future_idx"][b],d["future_idx"][c]])
            values=vectors[tensor(ids,device).long()];cats=tensor(d["cat"][b],device).long()[:,None].expand(-1,2)
            wt=tensor(d["weight"][b],device)
            for k,m in models.items():
                m.eval();items=m.items(values)
                sb=m.utility(m.buyer(*bv),items,cats);sc=m.utility(m.buyer(*cv),items,cats)
                delta=.5*(sb[:,0]-sb[:,1]+sc[:,1]-sc[:,0])
                acc[k]+=torch.stack([wt.sum(),(wt*(delta>0)).sum(),(wt*F.softplus(-delta)).sum()]).cpu().numpy()
    return {"rows":len(left),"delta_accuracy_and_logloss":{k:(x[1:]/x[0]).tolist() if x[0]>0 else None for k,x in acc.items()}}


def train(d,work,device,batch_size):
    fit,hold,record=verify(d)
    fields=["hist_idx","negative_idx",*ARMS.values()]
    vec,rem=table_and_remap(RAW_TRAIN,*[d[k] for k in fields])
    for k,v in zip(fields,rem):d[k]=v
    vec=vec.to(device)
    ix,ih=np.flatnonzero(fit),np.flatnonzero(hold)
    # Keep feed-balanced weight after common collision filtering and normalize the mean gradient across minibatches.
    _,codes=np.unique(d["feed"],return_inverse=True)
    tot=np.bincount(codes,weights=d["weight"]*(fit|hold))
    d["weight"]=(d["weight"]/np.maximum(tot[codes],1e-10)).astype(np.float32)
    mean_weight=float(d["weight"][fit].mean())
    models={}; opts={};sched={};rng=np.random.default_rng(SEED)
    for k in ARMS:
        torch.manual_seed(SEED)
        models[k]=ProspectModel().to(device)
        opts[k]=torch.optim.AdamW(models[k].parameters(),lr=.001,weight_decay=.008)
        sched[k]=torch.optim.lr_scheduler.CosineAnnealingLR(opts[k],T_max=max(1,EPOCHS*math.ceil(len(ix)/batch_size)),eta_min=.00010)
    record.update(seed=SEED,epochs=EPOCHS,batch=batch_size,loss="weighted market choice + 0.3 balanced reciprocal identification",
        independent_initialization=True,trainable_parameters=sum(x.numel() for x in models["real"].parameters()),device=str(device),
        gpu=torch.cuda.get_device_name() if device.type=="cuda" else None,epoch_metrics=[])
    for epoch in range(EPOCHS):
        start=time.monotonic()
        shuffled=rng.permutation(ix);sums={k:np.zeros(2) for k in ARMS}
        for m in models.values():m.train()
        for a in range(0,len(shuffled),batch_size):
            b=shuffled[a:a+batch_size];ctx=profile(d,b,device,vec)
            order,okay=donor_indices(d["cat"][b],d["ts"][b],d["uid"][b],rng)
            # A collision in any arm removes the example from every reciprocal loss.
            for f in ARMS.values():okay&=d[f][b]!=d[f][b[order]]
            j=tensor(order,device).long();keep=tensor(okay,device)
            w=tensor(d["weight"][b]/mean_weight,device)
            cpu=torch.random.get_rng_state();gpu=torch.cuda.get_rng_state() if device.type=="cuda" else None
            for k,field in ARMS.items():
                torch.random.set_rng_state(cpu)
                if gpu is not None:torch.cuda.set_rng_state(gpu)
                model=models[k];buyer=model.buyer(*ctx)
                v,msk,cats=masked_candidates(d,field,b,device,vec)
                item=model.items(v)
                personal=model.utility(buyer,item,cats)
                choice=-F.log_softmax((personal+item[-1]).masked_fill(~msk,-1e4),1)[:,0]
                swapped=tuple(t[j,:1] for t in item)
                other=model.utility(buyer,swapped,cats[j,:1])[:,0]
                # A cycle is not always an involution. Compute the reverse cross-assignment with the donor buyer explicitly.
                reverse=model.utility(tuple(t[j] for t in buyer),tuple(t[:,:1] for t in item),cats[:,:1])[:,0]
                gap=.5*(personal[:,0]+personal[j,0]-other-reverse)
                pair=(F.softplus(-gap)*keep*w).sum()/(keep.sum().clamp_min(1))
                loss=torch.mean(choice*w)+.3*pair
                opt=opts[k];opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.5);opt.step();sched[k].step()
                sums[k]+=np.array([float((choice*w).mean().detach()),float(pair.detach())])*len(b)
        stats=source_check(models,vec,d,ih,device)
        tick={"epoch":epoch+1,"seconds":time.monotonic()-start,"fit_choice_and_reciprocal":{k:(s/len(ix)).tolist() for k,s in sums.items()},
              "held_by_model_and_positive_domain":stats}
        record["epoch_metrics"].append(tick)
        print("Prospective epoch",epoch+1,round(tick["seconds"],2),{k:v["real"] for k,v in stats.items()},flush=True)
    record["held_future_assignment"]=future_assignment(models,vec,d,ih,device)
    for k,m in models.items():torch.save(m.state_dict(),work/f"{k}.pt")
    (work/"training.json").write_text(json.dumps(record,indent=2)+"\n")
    return models


def export(models,work,device):
    with np.load(CHOICE/"val.npz") as f:d={k:f[k] for k in ("feed","offset","item","target","user","hist_idx","hcat","htype","hsource","cat","cand_idx")}
    vec,(d["hist_idx"],d["cand_idx"])=table_and_remap(RAW_VAL,d["hist_idx"],d["cand_idx"]);vec=vec.to(device)
    off=d["offset"];n=np.diff(off);ordered=np.argsort(n)
    pred={k:np.empty(len(d["item"]),np.float32) for k in models}
    with torch.inference_mode():
        for m in models.values():m.eval()
        for a in range(0,len(n),48):
            rows=ordered[a:a+48];pos=np.arange(n[rows].max());active=pos<n[rows,None]
            ix=np.where(active,off[rows,None]+pos,0); cats=tensor(d["cat"][ix],device).long()
            ctx=profile(d,rows,device,vec);v=vec[tensor(d["cand_idx"][ix],device).long()]
            for k,m in models.items():pred[k][ix[active]]=m.utility(m.buyer(*ctx),m.items(v),cats).cpu().numpy()[active]
    assert all(np.isfinite(v).all() for v in pred.values())
    frame=pl.DataFrame({"feed_id":np.repeat(d["feed"],n),"item_id":d["item"],"target":d["target"],**pred}).sort("feed_id","item_id")
    frame.write_parquet(work/"predictions.parquet")


def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--work",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),required=True);p.add_argument("--batch",type=int,default=384)
    p.add_argument("--skip-export",action="store_true");p.add_argument("--export-only",action="store_true");args=p.parse_args()
    args.work.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(3);torch.set_float32_matmul_precision("high");device=torch.device(args.device)
    if args.export_only:
        models={}
        for k in ARMS:
            models[k]=ProspectModel().to(device);models[k].load_state_dict(torch.load(args.work/f"{k}.pt",map_location=device,weights_only=True))
    else:
        source_hash=digest(args.data)
        with np.load(args.data) as f:d={k:f[k] for k in ("uid","feed","ts","next_ts","weight","user","hist_idx","hcat","htype","hsource","cat","negative_idx","held",*ARMS.values())}
        models=train(d,args.work,device,args.batch)
        receipt=json.loads((args.work/"training.json").read_text())
        receipt.update(data_sha256=source_hash,model_sha256={k:digest(args.work/f"{k}.pt") for k in ARMS},
                       torch=torch.__version__,numpy=np.__version__)
        (args.work/"training.json").write_text(json.dumps(receipt,indent=2)+"\n")
    if not args.skip_export:export(models,args.work,device)


if __name__=="__main__":main()
