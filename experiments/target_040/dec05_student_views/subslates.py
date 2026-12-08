"""Vary the competitors shown to a frozen FDX while preserving coverage of every candidate."""
from dataclasses import replace
import gc
import json

import numpy as np
import torch
from avito_ranker.model import Ranker
from avito_ranker.model.config import RankerConfig
from avito_ranker.model.inputs import InputView

from ..dec04_readout.ridge import digest,score,zscore
from ..dec04_stack import scores
from ..dec05_native_ft.run import load_eval
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_expand.checkpoint import FILES,STUDENT
from ..dec05_student_stale_category.infer import OUT as STALE
from ..dec05_teacher_gate.student import memory_batch
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .evaluate import OUT

DEST=OUT/"subslates"
SEED=316819
FIELDS=("candidate_row","candidate_embedding","candidate_unit","candidate_no_embedding",
        "candidate_category","candidate_numeric","inputs")


def compact(batch,keep):
    b,m=keep.shape
    counts=keep.sum(1)
    if torch.any(counts<1):raise ValueError("Empty subslate")
    w=int(counts.max().item())
    ix=torch.argsort(~keep,dim=1,stable=True)[:,:w]
    valid=torch.arange(w,device=ix.device)[None]<counts[:,None]
    ix=torch.where(valid,ix,ix[:,:1])
    groups=torch.arange(b,device=ix.device)[:,None]
    fields={name:getattr(batch,name)[groups,ix] for name in FIELDS}
    out=replace(batch,feed_size=counts,candidate_mask=valid,**fields)
    return out,ix,groups


@torch.inference_mode()
def infer(split,net,data):
    names=("raw","frozen_dense","recomputed")
    if all((DEST/f"{k}-{split}.npy").exists() for k in names):return
    random_key=np.random.default_rng(SEED).random(data.n_candidates,dtype="f4")
    pred={k:np.full(data.n_candidates,np.nan,"f4") for k in names}
    for step,ids in enumerate(data.plan_batches(np.arange(data.n_feeds),2048,24)):
        batch=data.gather(ids)
        key=torch.from_numpy(random_key[batch.candidate_row.numpy()]).to("cuda")
        batch=replace(memory_batch(batch,"cuda"),position=None,target=None)
        if batch.finetune_extras is not None or batch.domain_mix is not None:raise ValueError("Unexpected extra inputs")
        mask=batch.candidate_mask
        # A uniformly random partition, balanced to within one candidate per view.
        fold=key.masked_fill(~mask,2.).argsort(dim=1,stable=True).argsort(dim=1)%4
        dense=net.dense_features(batch)
        row=batch.candidate_row[mask].cpu().numpy()
        with torch.autocast("cuda",dtype=torch.bfloat16):raw=net(batch,dense).float()
        pred["raw"][row]=raw[mask].cpu().numpy()
        short=batch.feed_size<16
        accum={name:torch.zeros_like(raw) for name in names[1:]}
        count=torch.zeros_like(raw,dtype=torch.int32)
        for k in range(4):
            keep=mask&((fold!=k)|short[:,None])
            view,ix,groups=compact(batch,keep)
            valid=view.candidate_mask
            ref=raw[groups,ix]
            alt={"frozen_dense":dense[groups,ix],"recomputed":net.dense_features(view)}
            for name,d in alt.items():
                with torch.autocast("cuda",dtype=torch.bfloat16):s=net(view,d).float()
                # Align additive constants on the same retained candidates.
                delta=(s-ref).masked_fill(~valid,0.)
                delta-=delta.sum(1,keepdim=True)/valid.sum(1,keepdim=True)
                delta=delta.masked_fill(~valid|short[:,None],0.)
                accum[name].scatter_add_(1,ix,delta)
            count.scatter_add_(1,ix,valid.int())
        expected=(3+short.int())[:,None].expand_as(count)
        if not torch.equal(count[mask],expected[mask]):raise ValueError("Incomplete coverage")
        for name,val in accum.items():
            pred[name][row]=(raw+val/count.clamp_min(1))[mask].cpu().numpy()
        if (step+1)%256==0:print(split,step+1,"batches",flush=True)
    for name,p in pred.items():
        if not np.isfinite(p).all():raise ValueError("Unfilled score vector")
        write_array(DEST/f"{name}-{split}.npy",p)


def evaluate():
    v,g,labels,t,kt,masks,_=split_data()
    u,f,y=v["user_id"].to_numpy(),v["feed_id"].to_numpy(),labels["target"].to_numpy()
    ref=json.loads((STALE/"stochastic.json").read_text())
    rec={"seed":SEED,"parts":4,"retained_views_per_item":3,"minimum_length":16,"fixed_share":.125,
         "checkpoint":digest(FILES["source"]),"scope":"427302 directly supervised slates on common 630241 roster"}
    for split,tab in (("val",v),("test",t)):
        n=tab["M"].to_numpy()
        p={k:np.load(DEST/f"{k}-{split}.npy") for k in ("raw","frozen_dense","recomputed")}
        stored=np.load(STUDENT/f"source-{split}.npy")
        mae=float(abs(p["raw"]-stored).mean())
        if mae>.035:raise ValueError("Different base inputs")
        rec[split+"_raw_mae"]=mae
        for mode in (("oof","temporal") if split=="val" else ("test",)):
            inc=np.load(STALE/f"stochastic-skip-{mode}.npy")
            vals={**p,"incumbent":inc}
            for k in ("frozen_dense","recomputed"):vals[k+"_fixed"]=inc+.125*(zscore(p[k],n)-zscore(p["raw"],n))
            if mode=="test":
                rec["submission"]=blend.serialize_submission(DEST/"submission.parquet",vals["recomputed_fixed"],kt,blend.TEMPLATE)
                break
            mask=masks["all" if mode=="oof" else "late"]
            per={k:score(n,y,b)[mask] for k,b in vals.items()}
            met={}
            for k,b in vals.items():
                official,sig=scores.official_report(labels,b,v,g,{"held":mask})
                np.testing.assert_allclose(official["held"],per[k].mean(),atol=2e-10,rtol=0.)
                met[k]=official["held"]
            np.testing.assert_allclose(met["incumbent"],ref["metrics"][mode]["skip"]["wave"],atol=2e-10,rtol=0.)
            for a,b in (("recomputed","raw"),("recomputed","frozen_dense"),("recomputed_fixed","incumbent")):
                met[a+"_minus_"+b]=blend.pair(per[a],per[b],u[mask],f[mask])
            rec[mode]=met
            rec["organizer"]=sig
    (DEST/"results.json").write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")
    print(rec["oof"]["recomputed_fixed"],rec["temporal"]["recomputed_fixed"],flush=True)


if __name__=="__main__":
    DEST.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    _,total=torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(1.*1024**3/total)
    ck=torch.load(FILES["source"],weights_only=True,map_location="cpu",mmap=True)
    cfg=RankerConfig.from_dict(ck["config"])
    net=Ranker(cfg).cuda().eval()
    net.load_state_dict(ck["model"])
    bare=InputView(tuple(c for c in cfg.view.columns if c.file.startswith("ctx_")))
    for split in ("val","test"):
        data=load_eval(split,bare,"cpu")
        if data.view!=cfg.view:raise ValueError("Unexpected view")
        infer(split,net,data)
        del data
        gc.collect()
    evaluate()
