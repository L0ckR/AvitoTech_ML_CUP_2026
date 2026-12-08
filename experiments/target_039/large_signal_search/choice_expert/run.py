"""Fit on observed production choices and export scores for the complete official val."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import polars as pl
import torch
from torch.nn import functional as F

from ..market.graph import RAW_TRAIN, RAW_VAL, embeddings
from ...learner.fit import FIT_END, TUNE_END
from .model import ChoiceExpert


HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-choice-expert")
CUT = 1789689600


class Data:
    def __init__(self, path, source, device):
        with np.load(path) as data:
            self.d = {k:data[k] for k in data.files}
        # Index 0 here is a synthetic missing vector. Original index 0 stays valid.
        self.emb = embeddings(source)
        union = np.unique(np.r_[self.d["hist_idx"].ravel(),self.d["cand_idx"].ravel()])
        union = union[union>=0]
        index = np.zeros(int(union.max())+2,dtype=np.int32)
        index[union+1] = np.arange(1,len(union)+1,dtype=np.int32)
        for k in ("hist_idx","cand_idx"):
            self.d[k] = index[self.d[k]+1]
        table = np.empty((len(union)+1,128),np.int8)
        table[0] = 0
        for start in range(0,len(union),100000):
            part = union[start:start+100000]
            table[1+start:1+start+len(part)] = self.emb[part]
        self.embed = torch.from_numpy(table).to(device)
        self.device = device
        print("Packed item vectors",len(union),path,flush=True)

    def get(self,key,idx):
        return torch.from_numpy(self.d[key][idx]).to(self.device)

    def profile(self,model,idx):
        code = self.get("hcat",idx).long()
        return model.buyer(self.get("user",idx),self.embed[self.get("hist_idx",idx).long()],
                           code.clamp_min(0),self.get("htype",idx).long().clamp_min(0),
                           self.get("hsource",idx).long().clamp_min(0),code>=0)

    def item(self,model,idx):
        return model.items(self.embed[self.get("cand_idx",idx).long()])


def forward(model,data,b):
    buyer = data.profile(model,b)
    vec,latent = data.item(model,b)
    category = data.get("cat",b).long().clamp_min(0)
    intrinsic = model.intrinsic(latent,category,data.get("raw",b))
    personal = model.personal(buyer,vec,latent,category)
    offset = model.nuisance(data.get("slot",b).long(),data.get("maxpos",b).long())
    return buyer,vec,latent,category,intrinsic,personal,offset,data.get("mask",b).bool()


def other_in_category(categories,rng):
    order = np.argsort(categories,kind="stable")
    donor = np.arange(len(order))
    for idx in np.split(order,np.flatnonzero(np.diff(categories[order]))+1):
        if len(idx)>1:
            group = rng.permutation(idx)
            donor[group] = np.roll(group,1)
    return donor


def production_check(model,data,idx):
    model.eval()
    stats = []
    with torch.inference_mode():
        for a in range(0,len(idx),384):
            b = idx[a:a+384]
            _,_,_,_,intr,pers,offset,mask = forward(model,data,b)
            out = []
            for score in (intr+pers+offset,intr+offset,intr+pers,intr):
                s = score.masked_fill(~mask,-1e4)
                out.extend([(-F.log_softmax(s,dim=1)[:,0]).sum().item(), (s.argmax(1)==0).sum().item()])
            stats.append(out)
    return (np.sum(stats,axis=0)/len(idx)).reshape(4,2).tolist()


def fit(seed,epochs,batch_size,device,limit):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = Data(WORK/"train.npz",RAW_TRAIN,device)
    d = data.d
    train = np.flatnonzero(d["timestamp"]<CUT)
    # All held buyers with a known id are distinct from the production optimizer's cohort.
    users = np.unique(d["uid"][train])
    held = np.flatnonzero((d["timestamp"]>=CUT) & (d["uid"]>0) & ~np.isin(d["uid"],users))
    held = rng.choice(held,min(8192,len(held)),replace=False)
    if limit:
        train=rng.choice(train,min(limit,len(train)),replace=False)
        held=held[:128]
    model = ChoiceExpert().to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.004)
    steps_per = math.ceil(len(train)/batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=.0014,total_steps=epochs*steps_per,
                                                  pct_start=.10,div_factor=7,final_div_factor=20)
    assert (d["target"][train,0]==1).all() and (d["target"][train,1:]==0).all()
    record = {"seed":seed,"epochs":epochs,"batch":batch_size,"fit_feeds":len(train),"hold_feeds":len(held),
              "cutoff":CUT,"torch":torch.__version__,"device":str(device),
              "gpu":torch.cuda.get_device_name() if device.type=="cuda" else None,"losses":[]}
    for epoch in range(epochs):
        order=rng.permutation(train)
        model.train()
        sums=np.zeros(3)
        tic=time.monotonic()
        for a in range(0,len(order),batch_size):
            b=order[a:a+batch_size]
            buyer,vec,latent,category,intr,pers,offset,mask=forward(model,data,b)
            target = torch.zeros(len(b),device=device,dtype=torch.long)
            ce=F.cross_entropy((intr+pers+offset).masked_fill(~mask,-1e4),target)
            base=F.cross_entropy((intr+offset).masked_fill(~mask,-1e4),target)
            donors=other_in_category(d["cat"][b,0],rng)
            keep=(donors!=np.arange(len(b))) & ((d["uid"][b]==0)|(d["uid"][b]!=d["uid"][b[donors]]))
            # Only signed catalogue vectors and category move between buyers. Dyadic f1–f3 stay on the real slate.
            ix=torch.as_tensor(donors,device=device)
            counter=model.personal(buyer,vec[ix,:1],latent[ix,:1],category[ix,:1]).squeeze(1)
            active=torch.as_tensor(keep,device=device)
            identity=(F.softplus(counter-pers[:,0])*active).sum()/active.sum().clamp_min(1)
            loss=ce+.15*base+.18*identity
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            optimizer.step()
            schedule.step()
            sums+=np.array([ce.item(),base.item(),identity.item()])*len(b)
        check=production_check(model,data,held)
        record["losses"].append({"choice_and_intrinsic_and_identity":(sums/len(order)).tolist(),
                                 "held_logloss_accuracy_in_order_full_plus_pos_intr_plus_pos_full_intr":check,
                                 "seconds":time.monotonic()-tic})
        print("Epoch",epoch+1,record["losses"][-1],flush=True)
    if not limit:
        torch.save(model.state_dict(),WORK/f"expert-{seed}.pt")
        (HERE/f"training-{seed}.json").write_text(json.dumps(record,indent=2)+"\n")
    return model


def validation(model,device,seed):
    data=Data(WORK/"val.npz",RAW_VAL,device)
    d=data.d
    offsets=d["offset"].astype(np.int64)
    n=np.diff(offsets)
    f=np.repeat(d["feed"],n)
    assert (n>=5).all() and (np.diff(d["feed"])>0).all()
    wave=(d["timestamp"]>FIT_END).astype(int)+(d["timestamp"]>TUNE_END).astype(int)
    major=np.array([np.bincount(d["cat"][a:b]).argmax() for a,b in zip(offsets[:-1],offsets[1:])])
    # Validation placebo only. A strictly earlier September 22 donor for each held slate.
    # For fit slates use the same earliest-wave donor bank, with distinct feed and known buyer.
    bank=np.flatnonzero(wave==0)
    strata=np.digitize(n,[16,32,51,120,220])
    rng=np.random.default_rng(9181)
    donors=np.empty(len(n),int)
    for i in range(len(n)):
        eligible=(d["feed"][bank]!=d["feed"][i]) & ((d["uid"][i]==0)|(d["uid"][bank]!=d["uid"][i]))
        match=(major[bank]==major[i])
        best=bank[eligible & match & (strata[bank]==strata[i])]
        if not len(best): best=bank[eligible & match]
        if not len(best): best=bank[eligible]
        donors[i]=rng.choice(best)
    result=np.zeros((len(f),3),np.float32)
    model.eval()
    with torch.inference_mode():
        bysize=np.argsort(n)
        for a in range(0,len(n),48):
            b=bysize[a:a+48]
            cols=np.arange(n[b].max())
            valid=cols[None,:]<n[b,None]
            ids=np.where(valid,offsets[b,None]+cols,0)
            vec,latent=data.item(model,ids)
            category=data.get("cat",ids).long()
            intrinsic=model.intrinsic(latent,category,data.get("raw",ids))
            own=model.personal(data.profile(model,b),vec,latent,category)
            other=model.personal(data.profile(model,donors[b]),vec,latent,category)
            scores=torch.stack((intrinsic+own,intrinsic,intrinsic+other),dim=2).cpu().numpy()
            result[ids[valid]]=scores[valid]
    assert np.isfinite(result).all()
    frame=pl.DataFrame({"feed_id":f,"item_id":d["item"],"target":d["target"],"direct":result[:,0],
                        "intrinsic":result[:,1],"donor":result[:,2]})
    name="validation-predictions.parquet" if seed==42 else f"validation-predictions-{seed}.parquet"
    temp=WORK/f"{name}.partial"
    frame.write_parquet(temp)
    temp.replace(WORK/name)
    print("Validation predictions",len(frame),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--batch",type=int,default=512)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--predict-only",action="store_true")
    args=p.parse_args()
    device=torch.device(args.device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    if args.predict_only:
        model=ChoiceExpert().to(device)
        model.load_state_dict(torch.load(WORK/f"expert-{args.seed}.pt",map_location=device,weights_only=True))
    else:
        model=fit(args.seed,args.epochs,args.batch,device,args.limit)
    if not args.limit: validation(model,device,args.seed)


if __name__=="__main__":
    main()
