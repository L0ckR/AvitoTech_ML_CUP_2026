"""Decode the anonymously recovered catalogue group for unseen listing IDs from item vectors."""
import json
from pathlib import Path
import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

from .build import WORK,HERE
from ..market.graph import ROSTER,RAW_VAL,RAW_TRAIN,embeddings


def sample():
    with np.load(WORK/"refined.npz") as d:
        allid,labels=d["ids"],d["group"]
    rng=np.random.default_rng(202611207)
    test=rng.random(len(allid))<.022
    consider=rng.random(len(allid))<.21
    selected=np.sort(np.flatnonzero(test|consider))
    ids,label,held=allid[selected],labels[selected],test[selected]
    index=np.full(len(ids),-1,np.int32)
    categories=np.zeros(len(ids),np.int8)
    vu=(pl.scan_parquet(str(RAW_VAL/"impressions/*.parquet")).select("user_id").filter(pl.col("user_id")>0)
        .unique().collect()["user_id"])
    files=list(json.loads(ROSTER.read_text()).values())
    for path in files:
        df=(pl.scan_parquet(path).filter(~pl.col("user_id").is_in(vu.implode()))
            .select("item_id","item_id__embedding_idx","category_id").collect().explode(pl.all()))
        item=df["item_id"].to_numpy()
        ix=df["item_id__embedding_idx"].to_numpy()
        dest=np.searchsorted(ids,item).clip(max=len(ids)-1)
        ok=(ids[dest]==item)&(ix>=0)
        index[dest[ok]]=ix[ok]
        categories[dest[ok]]=df["category_id"].to_numpy()[ok]
    use=index>=0
    np.savez(WORK/"cold_train.npz",ix=index[use],cat=categories[use],label=label[use],held=held[use],id=ids[use])
    print("Cold classifier rows",sum(use),flush=True)


class Decoder(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(128,384),nn.LayerNorm(384),nn.GELU(),nn.Dropout(.12),
                               nn.Linear(384,256),nn.LayerNorm(256),nn.GELU(),nn.Linear(256,k))

    def forward(self,x):
        return self.net(F.normalize(x.float(),dim=1)*np.sqrt(128.))


def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--sample",action="store_true")
    args=p.parse_args()
    if args.sample:
        sample()
        return
    torch.manual_seed(193)
    rng=np.random.default_rng(193)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(WORK/"cold_train.npz") as d:
        ix,cat,y,held=(d[k] for k in ("ix","cat","label","held"))
    X=torch.from_numpy(embeddings(RAW_TRAIN)[ix]).to(device)
    Y=torch.from_numpy(y.astype(np.int64)).to(device)
    k=int(y.max())+1
    model=Decoder(k).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.008)
    train=np.flatnonzero(~held)
    for epoch in range(4):
        perm=rng.permutation(train)
        model.train()
        for a in range(0,len(perm),1536):
            index=torch.as_tensor(perm[a:a+1536],device=device)
            loss=F.cross_entropy(model(X[index]),Y[index])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch==2:
            for g in opt.param_groups: g["lr"]*=.33
        print("Decoder epoch",epoch+1,flush=True)
    model.eval()
    test=np.flatnonzero(held)
    counts=np.bincount(cat[train].astype(np.int64)*k+y[train],minlength=128*k).reshape(128,k)
    expected=counts[cat[test]].argmax(1)
    accurate,rank5,loss=0,0,0.
    with torch.inference_mode():
        for a in range(0,len(test),4096):
            index=torch.as_tensor(test[a:a+4096],device=device)
            logits=model(X[index])
            obj=Y[index]
            accurate+=(logits.argmax(1)==obj).sum().item()
            rank5+=(logits.topk(5).indices==obj[:,None]).any(1).sum().item()
            loss+=F.cross_entropy(logits,obj,reduction="sum").item()
        raw=embeddings(RAW_VAL)
        labels=np.empty((len(raw),8),np.int16)
        probs=np.empty((len(raw),8),np.float16)
        for a in range(0,len(raw),4096):
            z=torch.from_numpy(np.array(raw[a:a+4096],copy=True)).to(device)
            posterior=model(z).softmax(1).topk(8)
            labels[a:a+len(z)]=posterior.indices.cpu().numpy()
            probs[a:a+len(z)]=posterior.values.cpu().numpy()
    np.savez(WORK/"cold_val.npz",label=labels,prob=probs)
    torch.save(model.state_dict(),WORK/"cold_decoder.pt")
    report={"training_items":len(train),"held_ids":len(test),"known_groups":k-1,
            "held_accuracy":accurate/len(test),"held_top5":rank5/len(test),"held_loss":loss/len(test),
            "category_prior_accuracy":float(np.mean(expected==y[test])),"val_embeddings":len(labels)}
    (HERE/"cold_decoder.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    main()
