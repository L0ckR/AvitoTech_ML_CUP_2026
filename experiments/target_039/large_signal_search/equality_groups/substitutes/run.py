"""Paired specialization for choices among observed alternatives in the same entity."""
import json
import numpy as np
import polars as pl
import torch
from torch.nn import functional as F
from ...choice_expert.model import ChoiceExpert
from ...choice_expert.run import Data,WORK as CHOICE,CUT
from ...market.graph import RAW_TRAIN,RAW_VAL
from .sample import WORK,HERE


class HostData(Data):
    """Keep the catalogue in RAM while the two models share the local GPU."""
    def __init__(self,path,source,device):
        super().__init__(path,source,torch.device("cpu"))
        self.device=device

    def vectors(self,field,indices):
        ix=torch.from_numpy(self.d[field][indices]).long()
        return self.embed[ix].to(self.device)

    def profile(self,m,indices):
        cat=self.get("hcat",indices).long()
        return m.buyer(self.get("user",indices),self.vectors("hist_idx",indices),cat.clamp_min(0),
                       self.get("htype",indices).long().clamp_min(0),self.get("hsource",indices).long().clamp_min(0),cat>=0)

    def item(self,m,indices):
        return m.items(self.vectors("cand_idx",indices))


def model_on(device):
    m=ChoiceExpert().to(device)
    m.load_state_dict(torch.load(CHOICE/"expert-42.pt",map_location=device,weights_only=True))
    m.requires_grad_(False)
    for block in (m.interest,m.query,m.key,m.value,m.user):
        block.requires_grad_(True)
    return m


def logits(m,data,source,ix,indices):
    rows=source["row"][indices]
    buyer=data.profile(m,rows)
    geom=data.embed[ix[indices].long()].to(data.device)
    vec,latent=m.items(geom)
    cat=torch.as_tensor(source["cat"][indices],device=data.device).long()
    intrinsic=m.intrinsic(latent,cat,torch.as_tensor(source["raw"][indices],device=data.device))
    personal=m.personal(buyer,vec,latent,cat)
    slot=torch.as_tensor(source["slot"][indices],device=data.device).long()
    off=m.nuisance(slot,data.get("maxpos",rows).long())
    return intrinsic+personal,off


def fit(device):
    rng=np.random.default_rng(42541)
    torch.manual_seed(42541)
    with np.load(WORK/"pairs.npz") as z: source={k:z[k] for k in z.files}
    # Preserve the history table and prior buyer vectors exactly. Expand the catalogue lookup
    # with the pair-specific negatives, whose IDs need not occur in the previous sampled set.
    with np.load(CHOICE/"train.npz") as z: aux={k:z[k] for k in ("uid","timestamp","user","hist_idx","hcat","htype","hsource","maxpos")}
    aux["cand_idx"]=source["ix"]
    pack=WORK/"pair-vectors.npz"
    np.savez(pack,**aux)
    data=HostData(pack,RAW_TRAIN,device)
    ix=torch.from_numpy(data.d["cand_idx"])
    indices=source["row"]
    train=np.flatnonzero(aux["timestamp"][indices]<CUT)
    known=np.unique(aux["uid"][indices[train]])
    held=np.flatnonzero((aux["timestamp"][indices]>=CUT)&(aux["uid"][indices]>0)&~np.isin(aux["uid"][indices],known))
    held=rng.choice(held,min(12288,len(held)),replace=False)
    models=[model_on(device) for _ in range(2)]
    opt=[torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.00016,weight_decay=.007) for m in models]
    batch=640
    diagnostics={}
    for epoch in range(2):
        ids=rng.permutation(train)
        for m in models: m.train()
        for a in range(0,len(ids),batch):
            b=ids[a:a+batch]
            # Both branches see identical buyers, positives and dropout draws.
            cpu_rng=torch.random.get_rng_state()
            gpu_rng=torch.cuda.get_rng_state() if device.type=="cuda" else None
            for arm,(m,o) in enumerate(zip(models,opt)):
                torch.random.set_rng_state(cpu_rng)
                if gpu_rng is not None: torch.cuda.set_rng_state(gpu_rng)
                scores,off=logits(m,data,source,ix,b)
                difference=(scores+off)[:,0]-(scores+off)[:,arm+1]
                loss=F.softplus(-difference).mean()
                o.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
                o.step()
        for o in opt:
            for pg in o.param_groups: pg["lr"]*=.55
        print("Pair epoch",epoch+1,flush=True)
    base=model_on(device)
    with torch.inference_mode():
        for name,m in zip(("base","hard","matched"),(base,*models)):
            m.eval()
            wins=[]
            for a in range(0,len(held),512):
                scores,off=logits(m,data,source,ix,held[a:a+512])
                wins.append(torch.column_stack((scores[:,0]>scores[:,1],(scores+off)[:,0]>(scores+off)[:,1])).cpu().numpy())
            diagnostics[name]=np.vstack(wins).mean(0).tolist()
    report={"fit_feeds":len(train),"production_held":len(held),"hard_pair_accuracy_plain_and_position_adjusted":diagnostics}
    (HERE/"training.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)
    return models


def export(models,device):
    data=HostData(CHOICE/"val.npz",RAW_VAL,device)
    d=data.d
    offsets=d["offset"].astype(int)
    n=np.diff(offsets)
    f=np.repeat(d["feed"],n)
    values={}
    for key,m in zip(("base","hard","matched"),(model_on(device),*models)):
        m.eval()
        output=np.empty(len(f),np.float32)
        with torch.inference_mode():
            ix=np.argsort(n)
            for a in range(0,len(n),48):
                b=ix[a:a+48]
                col=np.arange(n[b].max()); mask=col<n[b,None]
                cid=np.where(mask,offsets[b,None]+col,0)
                vec,latent=data.item(m,cid)
                p=m.personal(data.profile(m,b),vec,latent,data.get("cat",cid).long())
                output[cid[mask]]=p.cpu().numpy()[mask]
        assert np.isfinite(output).all()
        values[key]=output
    pl.DataFrame({"feed_id":f,"item_id":d["item"],**values}).write_parquet(WORK/"predictions.parquet")


if __name__=="__main__":
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(4)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models=fit(device)
    export(models,device)
