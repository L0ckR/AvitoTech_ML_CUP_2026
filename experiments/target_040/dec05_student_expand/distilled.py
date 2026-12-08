"""Extend the six-teacher student from 427302 to 525606 supervised slates within the original roster."""
import argparse
import gc
import json

import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds,rows_of_feeds
from avito_ranker.model.config import RankerConfig
from avito_ranker.model.inputs import InputView
from avito_ranker.paths import recipe_dir
from avito_ranker.training.train import TrainingRecipe

from ..dec04_bounded_features.covis_inputs import attach
from ..dec04_native import distill,warm_covis
from ..dec04_native.train import experiment,HISTORY
from ..dec04_readout.ridge import digest as file_hash,score,zscore
from ..dec04_stack import scores
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_stale_category.infer import OUT as STALE
from ..fdx_pilot import blend
from ..fdx_pilot.large_subset import compact_subset
from ..fdx_pilot.train import write_array
from .checkpoint import FILES,STUDENT
from .large import DEST as PAIRED
from .panel import NATIVE,OUT,digest

DEST=OUT/"expanded-six-teachers"
SEED=7321


def panels():
    with np.load(PAIRED/"paired.npz") as p:fresh=np.sort(p["fresh"])
    base=np.load(NATIVE/"distilled/source-fidx.npy")
    with np.load(NATIVE/"panel-context-gaps.npz") as p:
        roster,prob=p["roster"],p["prob"]
    union=np.union1d(base,fresh)
    if len(base)!=427302 or len(fresh)!=98304 or len(union)!=525606 or len(roster)!=630241 or not np.isin(union,roster).all():
        raise ValueError("Invalid source expansion")
    return base,fresh,union,roster,prob


def prepare_targets():
    base,fresh,union,roster,prob=panels()
    tab=read_feeds("train")
    n=tab["M"].to_numpy()
    bare,cfg=views()
    extra=DEST/"new"
    extra.mkdir(exist_ok=True,parents=True)
    result=DEST/"targets.json"
    if result.exists():
        rec=json.loads(result.read_text())
        if rec["union_sha"]!=digest(union) or rec["soft_sha"]!=file_hash(DEST/"teacher.npy"):raise ValueError("Stored union differs")
        return
    with np.load(NATIVE/"panel-context-gaps.npz") as p:
        adapted,uniform=roster[p["adapted"]],roster[p["uniform"]]
    with np.load(NATIVE/"panel-density160.npz") as p:
        den=roster[p["adapted"]]
    c,arms=warm_covis.read_cohorts()
    covis_seen=np.union1d(adapted,c["roster"][arms["density"]])
    in_sample={k:np.isin(fresh,seen) for k,seen in (("exam",adapted),("uniform",uniform),("density",den),("native_covis",covis_seen))}
    recipe=json.loads((NATIVE/"distilled/soft-target-validation.json").read_text())["recipe"]
    data=compact_subset(tab,fresh,bare,"cpu",HISTORY,scattered=True)
    new,receipt=distill.produce(data,extra,torch.device("cuda"),in_sample,fresh,None,tab,prob[np.searchsorted(roster,fresh)],fixed_recipe=recipe)
    old_meta=json.loads((NATIVE/"distilled/teachers.json").read_text())
    for k in old_meta["aggregation"]["members"]:
        if receipt[k]!=old_meta[k]:raise ValueError("Different source teacher weights")
    del data
    gc.collect()
    oldfile=NATIVE/"distilled/teacher.npy"
    old=np.load(oldfile,mmap_mode="r")
    total=np.empty(n[union].sum(),"f4")
    dst=np.r_[0,np.cumsum(n[union])]
    for ids,q in ((base,old),(fresh,new)):
        off=np.r_[0,np.cumsum(n[ids])]
        if off[-1]!=len(q):raise ValueError("Teacher candidate count mismatch")
        index=np.searchsorted(union,ids)
        for j in range(0,len(ids),2048):
            sl=slice(j,j+2048)
            rr=rows_of_feeds(dst[index[sl]],n[ids[sl]])
            total[rr]=q[off[j]:off[min(j+2048,len(ids))]]
    if not np.isfinite(total).all():raise ValueError("Invalid merged soft targets")
    write_array(DEST/"teacher.npy",total)
    write_array(DEST/"source-fidx.npy",union)
    rec={"source_roster_sha":digest(roster),"source_roster":len(roster),"original_feeds":len(base),"original_sha":digest(base),
         "new_feeds":len(fresh),"new_sha":digest(fresh),"supervised_feeds":len(union),"union_sha":digest(union),
         "rows":len(total),"original_soft_sha":file_hash(oldfile),"soft_sha":file_hash(DEST/"teacher.npy"),
         "new_member_in_sample":{k:int(a.sum()) for k,a in in_sample.items()},"teachers":receipt}
    result.write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")
    print(rec,flush=True)


def views():
    ck=torch.load(FILES["source"],weights_only=True,map_location="cpu",mmap=True)
    cfg=RankerConfig.from_dict(ck["config"])
    return InputView(tuple(c for c in cfg.view.columns if c.file.startswith("ctx_"))),cfg


def train():
    base,fresh,ids,roster,prob=panels()
    rec=json.loads((DEST/"targets.json").read_text())
    if rec["union_sha"]!=digest(ids) or rec["soft_sha"]!=file_hash(DEST/"teacher.npy"):raise ValueError("Teacher checksum differs")
    tab=read_feeds("train")
    bare,cfg=views()
    dev=torch.device("cuda")
    data=compact_subset(tab,ids,bare,dev,HISTORY,scattered=True)
    attach("train",data,bare,ids)
    if data.view!=cfg.view or data.n_candidates!=rec["rows"]:raise ValueError("Incorrect expanded training features")
    soft=torch.from_numpy(np.load(DEST/"teacher.npy")).to(dev)
    p=prob[np.searchsorted(roster,ids)]
    experiment("exam-expanded",data,tab,dict(roster=ids,prob=p,adapted=np.arange(len(ids)),policy_fit_roster=len(roster)),
               data.view,cfg,TrainingRecipe.read(recipe_dir()/"student_wide.toml"),5,dev,SEED,DEST,bare,soft=soft,teacher_record=rec)


def evaluate():
    trained=DEST/"exam-expanded"
    rep={"targets":json.loads((DEST/"targets.json").read_text()),"recipe":"fifth epoch with seed 7321","fixed_share":.125}
    ref=json.loads((STALE/"stochastic.json").read_text())
    v,g,labels,t,kt,masks,_=split_data()
    u,f,y=v["user_id"].to_numpy(),v["feed_id"].to_numpy(),labels["target"].to_numpy()
    for split,tab in (("val",v),("test",t)):
        n=tab["M"].to_numpy()
        a=np.load(STUDENT/f"source-{split}.npy")
        b=np.load(trained/f"source-{split}.npy")
        for mode in (("oof","temporal") if split=="val" else ("test",)):
            inc=np.load(STALE/f"stochastic-skip-{mode}.npy")
            vals={"original":a,"expanded":b,"incumbent":inc,"fixed":inc+.125*(zscore(b,n)-zscore(a,n))}
            if split=="test":
                rep["submission"]=blend.serialize_submission(DEST/"submission.parquet",vals["fixed"],kt,blend.TEMPLATE)
                break
            mask=masks["all" if mode=="oof" else "late"]
            per={k:score(n,y,q)[mask] for k,q in vals.items()}
            met={}
            for name,q in vals.items():
                org,sig=scores.official_report(labels,q,v,g,{"held":mask})
                np.testing.assert_allclose(per[name].mean(),org["held"],rtol=0.,atol=2e-10)
                met[name]=org["held"]
            np.testing.assert_allclose(met["incumbent"],ref["metrics"][mode]["skip"]["wave"],atol=2e-10,rtol=0.)
            for x,z in (("expanded","original"),("fixed","incumbent")):met[x+"_minus_"+z]=blend.pair(per[x],per[z],u[mask],f[mask])
            rep[mode]=met
            rep["organizer"]=sig
    (DEST/"results.json").write_text(json.dumps(rep,indent=2,allow_nan=False)+"\n")
    print(rep["oof"]["fixed"],rep["temporal"]["fixed"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("targets","train","evaluate"))
    stage=parser.parse_args().stage
    DEST.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if stage=="targets":
        _,total=torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(1.7*1024**3/total)
        prepare_targets()
    elif stage=="train":train()
    else:evaluate()
