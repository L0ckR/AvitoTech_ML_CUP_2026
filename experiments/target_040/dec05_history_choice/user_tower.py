"""Reconstruct the user tower from visible history and isolate its unexplained direction."""
import gc
import json
from dataclasses import replace

import numba as nb
import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds,read_flat,read_item_embeddings
from avito_ranker.model import Ranker
from avito_ranker.model.config import RankerConfig
from avito_ranker.model.inputs import InputView

from ..dec04_readout.ridge import digest,score,zscore
from ..dec04_signal.collaborative import roster
from ..dec04_stack import scores
from ..dec05_native_ft.run import load_eval
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_expand.checkpoint import FILES,STUDENT
from ..dec05_student_expand.panel import digest as digest_ids
from ..dec05_student_stale_category.infer import OUT as STALE
from ..dec05_teacher_gate.student import memory_batch
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .evaluate import OUT as HISTORY

DEST=HISTORY/"user-tower"
SEED=844127
ARMS=("raw","toward","away","placebo")


@nb.njit
def history_vectors(feeds,off,h,index,bank):
    a=np.zeros((len(feeds),4,128),np.float32)
    cuts=np.array([1,5,20,64])
    for i,feed in enumerate(feeds):
        mean=np.zeros(128,np.float32)
        count=0;k=0
        for j in range(min(64,h[feed])):
            ix=index[off[feed]+j]
            if ix>=0:
                v=bank[ix].astype(np.float32)
                length=np.sqrt(np.sum(v*v))
                if length>0:
                    mean+=v/length
                    count+=1
            if j+1==cuts[k]:
                a[i,k]=mean/max(1,count)
                k+=1
        for t in range(k,4):a[i,t]=mean/max(1,count)
    return a.reshape(len(feeds),512)


def unit(x):
    return x/np.linalg.norm(x,axis=1,keepdims=True).clip(min=1e-8)


def vectors(split,ids,table):
    h=table["H"].to_numpy()
    off=table["hist_off"].to_numpy()
    x=history_vectors(ids,off,h,read_flat(split,"hist_emb_idx"),read_item_embeddings(split))
    y=unit(read_flat(split,"user_emb")[ids].astype("f4"))
    cat=np.zeros(len(ids),"i4")
    non=h[ids]>0
    cat[non]=1+read_flat(split,"hist_category_id")[off[ids[non]]]
    return x,y,cat


def prepare():
    if (DEST/"reconstruction.json").is_file():return
    table,donors=roster()
    uid=table["user_id"].to_numpy()
    h=table["H"].to_numpy()
    ts=table["timestamp"].to_numpy()
    if len(donors)!=596680:raise ValueError("Unexpected common training bank")
    rng=np.random.default_rng(SEED)
    ids=np.sort(rng.choice(donors[h[donors]>0],73728,replace=False))
    cut=ids[np.argsort(ts[ids],kind="stable")[-8192]]
    use=ts[ids]<ts[cut]
    held=ts[ids]>=ts[cut]
    both=np.intersect1d(uid[ids[use]],uid[ids[held]])
    use&=~np.isin(uid[ids],both[both>0])
    x,y,cat=vectors("train",ids,table)
    use&=np.linalg.norm(y,axis=1)>.9
    held&=np.linalg.norm(y,axis=1)>.9
    if np.isin(uid[ids[use]][uid[ids[use]]>0],uid[ids[held]]).any():raise ValueError("Crossing buyer")
    xfit=x[use].astype("f8")
    mu=xfit.mean(0);xfit-=mu
    target=y[use].astype("f8")
    center=target.mean(0)
    xx=xfit.T@xfit+4*np.eye(xfit.shape[1])
    cell=cat[use]*5+np.digitize(h[ids[use]],[1,8,32,128])
    key=np.lexsort((np.arange(len(cell)),cell))
    perm=np.lexsort((rng.random(len(cell)),cell))
    null=target.copy()
    null[key]=target[perm]
    fits={}
    report={"train":int(use.sum()),"later_train":int(held.sum()),"source_ids":digest_ids(ids),
            "schema":"mean unit item embedding in the first 1, 5, 20, and 64 history events",
            "lambda":4,"time_cut":int(ts[cut]),"validation":{}}
    for name,v in (("visible",target),("null",null)):
        w=np.linalg.solve(xx,xfit.T@(v-center))
        fits[name]=w
        pred=(x[held]-mu)@w+center
        report["validation"][name]={"cosine":float(np.mean(np.sum(unit(pred)*y[held],axis=1))),
            "r2":float(1-np.sum((pred-y[held])**2)/np.sum((y[held]-center)**2))}
    for split in ("val","test"):
        t=read_feeds(split)
        xt,_,_=vectors(split,np.arange(len(t)),t)
        for name,w in fits.items():
            prediction=unit((xt-mu)@w+center).astype("f4")
            write_array(DEST/f"{name}-{split}.npy",prediction)
    (DEST/"reconstruction.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report,flush=True)


@torch.inference_mode()
def infer(split,net,data):
    if all((DEST/f"logit-{a}-{split}.npy").exists() for a in ARMS):return
    pred={k:np.full(data.n_candidates,np.nan,"f4") for k in ARMS}
    vectors={k:torch.from_numpy(np.load(DEST/f"{k}-{split}.npy")).cuda() for k in ("visible","null")}
    for i,ids in enumerate(data.plan_batches(np.arange(data.n_feeds),2048,24)):
        b=replace(memory_batch(data.gather(ids),"cuda"),target=None,position=None)
        u=b.user_unit.float()
        norm=b.user_embedding.float().norm(dim=1,keepdim=True)
        dirs={}
        for k,emb in vectors.items():
            ref=emb[b.feed_index]
            tangent=ref-(u*ref).sum(1,keepdim=True)*u
            tangent_norm=tangent.norm(dim=1,keepdim=True)
            dirs[k]=tangent/tangent_norm.clamp_min(1e-6)
            if k=="visible":size=(.5*tangent_norm).clamp(max=.25)
        size=size*((b.history_length[:,None]>0)&(norm>0))
        variants={"raw":u,"toward":u+size*dirs["visible"],"away":u-size*dirs["visible"],
                  "placebo":u-size*dirs["null"]}
        mask=b.candidate_mask
        row=b.candidate_row[mask].cpu().numpy()
        for arm,new in variants.items():
            if arm=="raw":view=b
            else:
                q=torch.nn.functional.normalize(new,dim=1)
                valid=size>0
                view=replace(b,user_unit=torch.where(valid,q,u),user_embedding=torch.where(valid,q*norm,b.user_embedding.float()))
            dense=net.dense_features(view)
            with torch.autocast("cuda",dtype=torch.bfloat16):a=net(view,dense)
            pred[arm][row]=a[mask].float().cpu().numpy()
        if (i+1)%384==0:print(split,i+1,"batches",flush=True)
    for k,a in pred.items():
        if not np.isfinite(a).all():raise ValueError("Invalid user-tower prediction")
        write_array(DEST/f"logit-{k}-{split}.npy",a)


def evaluate():
    rec={"reconstruction":json.loads((DEST/"reconstruction.json").read_text()),"fixed_share":.125,
         "checkpoint":digest(FILES["source"]),"max_tangent":.25}
    reference=json.loads((STALE/"stochastic.json").read_text())
    v,g,labels,t,kt,masks,_=split_data()
    u,f,y=v["user_id"].to_numpy(),v["feed_id"].to_numpy(),labels["target"].to_numpy()
    for split,tab in (("val",v),("test",t)):
        n=tab["M"].to_numpy()
        p={k:np.load(DEST/f"logit-{k}-{split}.npy") for k in ARMS}
        mae=float(abs(p["raw"]-np.load(STUDENT/f"source-{split}.npy")).mean())
        if mae>.035:raise ValueError("Original model does not reproduce")
        rec[split+"_raw_mae"]=mae
        for mode in (("oof","temporal") if split=="val" else ("test",)):
            inc=np.load(STALE/f"stochastic-skip-{mode}.npy")
            vals={**p,"incumbent":inc,"fixed":inc+.125*(zscore(p["away"],n)-zscore(p["raw"],n))}
            if mode=="test":
                rec["submission"]=blend.serialize_submission(DEST/"submission.parquet",vals["fixed"],kt,blend.TEMPLATE)
                break
            mask=masks["all" if mode=="oof" else "late"]
            per={k:score(n,y,b)[mask] for k,b in vals.items()}
            met={}
            for k,b in vals.items():
                org,sig=scores.official_report(labels,b,v,g,{"held":mask})
                np.testing.assert_allclose(org["held"],per[k].mean(),rtol=0.,atol=2e-10)
                met[k]=org["held"]
            np.testing.assert_allclose(met["incumbent"],reference["metrics"][mode]["skip"]["wave"],atol=2e-10,rtol=0.)
            for a,b in (("away","toward"),("away","placebo"),("away","raw"),("fixed","incumbent")):
                met[a+"_minus_"+b]=blend.pair(per[a],per[b],u[mask],f[mask])
            rec[mode]=met
            rec["organizer"]=sig
    (DEST/"results.json").write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")
    print(rec["oof"]["fixed"],rec["temporal"]["fixed"],flush=True)


if __name__=="__main__":
    DEST.mkdir(exist_ok=True,parents=True)
    prepare()
    torch.set_num_threads(1)
    _,total=torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(.8*1024**3/total)
    ck=torch.load(FILES["source"],weights_only=True,map_location="cpu",mmap=True)
    cfg=RankerConfig.from_dict(ck["config"])
    net=Ranker(cfg).cuda().eval()
    net.load_state_dict(ck["model"])
    bare=InputView(tuple(c for c in cfg.view.columns if c.file.startswith("ctx_")))
    for split in ("val","test"):
        data=load_eval(split,bare,"cpu")
        if data.view!=cfg.view:raise ValueError("Unexpected model inputs")
        infer(split,net,data)
        del data
        gc.collect()
    evaluate()
