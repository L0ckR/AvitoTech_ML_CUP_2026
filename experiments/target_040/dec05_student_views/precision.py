"""Separate dense-feature and transformer arithmetic in the same frozen FDX batches."""
import gc
import json
from dataclasses import replace

import numpy as np
import torch
from avito_ranker.data.loader import load_split
from avito_ranker.model import Ranker
from avito_ranker.model.blocks import tf32_matmul
from avito_ranker.model.config import RankerConfig
from avito_ranker.model.inputs import InputView

from ..dec04_readout.ridge import digest,score,zscore
from ..dec04_stack import scores
from ..dec05_archived_adapters.replay import OUT as ARCHIVE
from ..dec05_native_ft.run import load_eval
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_expand.checkpoint import FILES,STUDENT
from ..dec05_teacher_gate.bag_buyers import DEST as TREE
from ..dec05_teacher_gate.student import memory_batch
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .stochastic import FULL,OUT

DEST=OUT/"precision"
ARMS=("autocast","dense_fp32","fp32")


@torch.inference_mode()
def infer(split,net,data,area):
    if all((area/f"{k}-{split}.npy").exists() for k in ARMS):return
    pred={k:np.full(data.n_candidates,np.nan,"f4") for k in ARMS}
    for i,ids in enumerate(data.plan_batches(np.arange(data.n_feeds),2048,24)):
        b=replace(memory_batch(data.gather(ids),"cuda"),target=None,position=None)
        mask=b.candidate_mask
        rows=b.candidate_row[mask].cpu().numpy()
        with torch.autocast("cuda",dtype=torch.bfloat16):a=net(b)
        d=net.dense_features(b)
        with torch.autocast("cuda",dtype=torch.bfloat16):hybrid=net(b,d)
        fp=net(b,d)
        for k,result in zip(ARMS,(a,hybrid,fp),strict=True):
            pred[k][rows]=result[mask].float().cpu().numpy()
        if (i+1)%384==0:print(area.name,split,i+1,"batches",flush=True)
    for k,p in pred.items():
        if not np.isfinite(p).all():raise ValueError("Invalid precision output")
        write_array(area/f"{k}-{split}.npy",p)


def report(archive,area,checkpoint):
    v,g,labels,t,kt,masks,_=split_data()
    u,f,y=v["user_id"].to_numpy(),v["feed_id"].to_numpy(),labels["target"].to_numpy()
    mc=OUT/"stochastic-archive"
    ref=json.loads(((mc/"verified" if archive else TREE/"all-seeds")/"results.json").read_text())
    rec={"fixed_share":.125,"checkpoint_sha":digest(checkpoint),"tf32":False,
         "scope":"historical full" if archive else "common 20%","columns":list(ARMS)}
    for split,tab in (("val",v),("test",t)):
        n=tab["M"].to_numpy()
        p={k:np.load(area/f"{k}-{split}.npy") for k in ARMS}
        stored=np.load(FULL/f"fdx-{split}.npy" if archive else STUDENT/f"source-{split}.npy")
        mae=float(abs(stored-p["autocast"]).mean())
        if mae>.035:raise ValueError("Stored source predictions differ")
        rec[split+"_stored_mae"]=mae
        rec[split+"_precision_mae"]={k:float(np.mean(abs(arr-p["fp32"]))) for k,arr in p.items()}
        if archive:extra=zscore(np.load(mc/f"log_mean_probability-{split}.npy"),n)-zscore(np.load(mc/f"deterministic-{split}.npy"),n)
        for mode in (("oof","temporal") if split=="val" else ("test",)):
            inc=zscore(np.load(ARCHIVE/f"{mode}.npy"),n)+.125*extra if archive else np.load(TREE/f"all-seeds/{mode}.npy")
            vals={**p,"incumbent":inc,"fixed":inc+.125*(zscore(p["fp32"],n)-zscore(p["autocast"],n))}
            if split=="test":
                rec["submission"]=blend.serialize_submission(area/"submission.parquet",vals["fixed"],kt,blend.TEMPLATE)
                break
            mask=masks["all" if mode=="oof" else "late"]
            per={k:score(n,y,b)[mask] for k,b in vals.items()}
            met={}
            for k,b in vals.items():
                org,sig=scores.official_report(labels,b,v,g,{"held":mask})
                np.testing.assert_allclose(per[k].mean(),org["held"],rtol=0.,atol=2e-10)
                met[k]=org["held"]
            np.testing.assert_allclose(met["incumbent"],ref[mode]["fixed" if archive else "ndcg"],atol=2e-10,rtol=0.)
            for a,b in (("dense_fp32","autocast"),("fp32","dense_fp32"),("fp32","autocast"),("fixed","incumbent")):
                met[a+"_minus_"+b]=blend.pair(per[a],per[b],u[mask],f[mask])
            rec[mode]=met
            rec["organizer"]=sig
    (area/"results.json").write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")
    print(area.name,rec["oof"]["fixed"],rec["temporal"]["fixed"],flush=True)


def main():
    torch.set_num_threads(1)
    _,total=torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(1.3*(1<<30)/total)
    with tf32_matmul(False,cudnn=False):
        for archive in (False,True):
            area=DEST/("archive" if archive else "bounded")
            area.mkdir(exist_ok=True,parents=True)
            path=FULL/"fdx.pt" if archive else FILES["source"]
            ck=torch.load(path,weights_only=True,map_location="cpu",mmap=True)
            cfg=RankerConfig.from_dict(ck["config"])
            net=Ranker(cfg).cuda().eval()
            net.load_state_dict(ck["model"])
            bare=InputView(tuple(c for c in cfg.view.columns if c.file.startswith("ctx_")))
            for split in ("val","test"):
                data=load_split(split,cfg.view,"cpu",256) if archive else load_eval(split,bare,"cpu")
                if data.view!=cfg.view:raise ValueError("Unexpected model inputs")
                infer(split,net,data,area)
                del data
                gc.collect()
            report(archive,area,path)
            del net


if __name__=="__main__":main()
