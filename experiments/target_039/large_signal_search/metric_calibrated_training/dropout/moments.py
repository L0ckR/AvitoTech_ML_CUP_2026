"""Recover head dropout moments from untouched pretrained r02 checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from neural_model import HistoryRanker
from neural_data import collate_feeds
from ....observation_model.neural_cache import load_data
from ....frozen_readout.measure import ANCHOR,FEATURES,VAL
from ....learner.fit import TEMPLATE

HERE=Path(__file__).resolve().parent
WORK=Path("/tmp/avito-r02-integration")
SEEDS=(42,666,2026)


def gelu_moments(h,head):
    dropout=head[3]
    assert isinstance(dropout,torch.nn.Dropout) and isinstance(head[5],torch.nn.GELU)
    h=h.float()
    linear=head[4]
    final=head[6]
    p=dropout.p
    m=linear(h)
    variance=F.linear(h.square(),linear.weight.square())*p/(1-p)
    s=(1+variance).sqrt()
    a=m/s
    cdf=torch.special.ndtr(a)
    density=torch.exp(-.5*a.square())*(2*np.pi)**(-.5)
    mean=final(m*cdf+variance*density/s)[:,0]
    derivative=cdf+a*density/(1+variance)
    adjoint=(derivative*final.weight)@linear.weight
    score_variance=(adjoint*h).square().sum(1)*p/(1-p)
    return mean,score_variance


def simulation(h,head,n,seed):
    generator=torch.Generator(device=h.device).manual_seed(seed)
    total=torch.zeros(len(h),dtype=torch.float64,device=h.device)
    second=torch.zeros_like(total)
    prob=torch.zeros_like(total)
    for j in range(0,n,32):
        width=min(32,n-j)
        mask=torch.rand((width,*h.shape),device=h.device,generator=generator)>=head[3].p
        logits=head[6](head[5](head[4](h[None,:,:]*mask/(1-head[3].p))))[:,:,0].double()
        total+=logits.sum(0)
        second+=logits.square().sum(0)
        prob+=logits.softmax(-1).sum(0)
    return torch.stack([total/n,second/n-(total/n).square(),prob/n],dim=1).cpu().numpy()


@torch.inference_mode()
def export(split,device):
    torch.set_num_threads(2)
    if device=="cuda":
        assert torch.cuda.is_available()
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    WORK.mkdir(exist_ok=True)
    chk=torch.load(ANCHOR,weights_only=True,map_location="cpu")
    data=load_data(VAL if split=="val" else TEMPLATE.parent,
                   FEATURES if split=="val" else FEATURES.parent/"test",chk)
    sort=data.keys.with_row_index("raw_index").sort(["feed_id","item_id"])
    sort.select("feed_id","item_id").write_parquet(WORK/(split+"-keys.parquet"))
    models=[];capture={}
    for seed in SEEDS:
        state=torch.load(ANCHOR.parent.parent/f"seed-{seed}"/"pretrained.pt",weights_only=True,map_location="cpu")
        assert state["feature_names"]==chk["feature_names"]
        for name,v in state["normalization"].items():
            np.testing.assert_array_equal(v,chk["normalization"][name])
        model=HistoryRanker(**state["model_params"]).to(device).eval()
        model.load_state_dict(state["state_dict"])
        def keep(module,inputs,output,owner=seed):
            capture[owner]=output
        model.head[3].register_forward_hook(keep)
        models.append(model)
    ordered=np.lexsort((np.diff(data.offsets),np.diff(data.history_offsets)//32,np.diff(data.offsets)//32))
    length=np.diff(data.offsets)
    rng=np.random.default_rng(66293)
    audited=set()
    if split=="val":
        for low,high in ((0,24),(24,51),(51,120),(120,301)):
            audited.update(rng.choice(np.flatnonzero((length>=low)&(length<high)),5,replace=False).tolist())
    src=sort["raw_index"].to_numpy()
    output=np.empty((len(src),3,3),"f4")
    audit=[]
    for start in range(0,len(ordered),32):
        ids=ordered[start:start+32]
        batch=collate_feeds([data[int(j)] for j in ids])
        batch={k:v.to(device) for k,v in batch.items()}
        mask=~batch["candidate_padding"]
        native=np.concatenate([np.arange(data.offsets[g],data.offsets[g+1]) for g in ids])
        for j,(seed,model) in enumerate(zip(SEEDS,models)):
            top=model(batch)[mask]
            h=capture.pop(seed)
            state=h[mask]
            mean,v=gelu_moments(state,model.head)
            assert torch.isfinite(mean).all() and torch.isfinite(v).all()
            output[native,j]=torch.stack([top,mean,v],dim=-1).cpu().numpy()
            if j==0:
                for at,g in enumerate(ids):
                    if int(g) in audited:
                        hh=h[at,mask[at]]
                        sim=simulation(hh,model.head,4096,seed+int(g))
                        audit.append((int(g),native[sum(length[ids[:at]]):sum(length[ids[:at+1]])].copy(),sim))
    np.save(WORK/(split+"-moments.npy"),output[src])
    if audit:
        row=np.concatenate([q[1] for q in audit])
        sim=np.concatenate([q[2] for q in audit])
        reverse=np.empty(len(src),"i4")
        reverse[src]=np.arange(len(src))
        np.savez(WORK/"simulation.npz",row=reverse[row],start=np.r_[0,np.cumsum([len(q[1]) for q in audit])],sim=sim)
    receipt=dict(split=split,feeds=len(length),rows=len(src),seeds=SEEDS,actual_head_dropout=[m.head[3].p for m in models],
                 checkpoint_sha256={s:hashlib.sha256((ANCHOR.parent.parent/f"seed-{s}"/"pretrained.pt").read_bytes()).hexdigest() for s in SEEDS},
                 audit_feeds=len(audit),samples_each=4096,device=device)
    (HERE/(split+"-export.json")).write_text(json.dumps(receipt,indent=2)+"\n")
    print(receipt,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=("val","test"))
    p.add_argument("--device",default="cuda")
    args=p.parse_args()
    export(args.split,args.device)
