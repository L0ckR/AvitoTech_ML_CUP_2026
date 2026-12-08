"""Repeat the first two full student epochs with a new seed on exactly the same 427,302 slates."""
import argparse
import hashlib
import json
from dataclasses import replace

import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds
from avito_ranker.model import Ranker
from avito_ranker.model.config import RankerConfig
from avito_ranker.model.inputs import InputView
from avito_ranker.paths import recipe_dir
from avito_ranker.training.train import TrainingRecipe

from ..dec04_bounded_features.covis_inputs import attach
from ..dec04_native.panel import OUT as NATIVE
from ..dec04_native.train import HISTORY, experiment
from ..dec04_readout.ridge import digest, score, zscore
from ..dec04_stack import scores
from ..dec05_history_choice.evaluate import anchor
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from ..fdx_pilot.large_subset import compact_subset

SOURCE = NATIVE/"distilled"
OUT = NATIVE.parent/"dec05_student_seeds"
SEED = 17321


def train(trajectory=False, five=False):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    info = json.loads((SOURCE/"exam-student/source.json").read_text())
    recv = json.loads((SOURCE/"teachers.json").read_text())
    ids = np.load(SOURCE/"source-fidx.npy")
    if hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()!=recv["fidx"] or len(ids)!=info["source_train_feeds"]:
        raise ValueError("Student roster differs from the original run")
    if len(ids)!=427302 or len(ids)!=len(np.unique(ids)) or info["source_seed"]==SEED:
        raise ValueError("Unexpected student roster or seed")
    state=torch.load(SOURCE/"exam-student/source.pt",map_location="cpu",weights_only=True)
    cfg=RankerConfig.from_dict(state["config"])
    bare=InputView(tuple(c for c in cfg.view.columns if c.file.startswith("ctx_")))
    with np.load(NATIVE/"panel-context-gaps.npz") as panel:
        roster=panel["roster"]
        row=np.searchsorted(roster,ids)
        np.testing.assert_array_equal(roster[row],ids)
        prob=panel["prob"][row]
        if len(roster)!=630241:raise ValueError("Different source budget")
    meta=read_feeds("train")
    dev=torch.device("cuda")
    data=compact_subset(meta,ids,bare,dev,HISTORY,scattered=True)
    attach("train",data,bare,ids)
    target=np.load(SOURCE/"teacher.npy")
    if data.n_candidates!=len(target) or data.view!=cfg.view or data.n_candidates!=info["candidate_rows"]:
        raise ValueError("Training rows or inputs differ")
    receipt={"soft_sha256":digest(SOURCE/"teacher.npy"),"teacher_file_sha256":digest(SOURCE/"teachers.json"),
             "initial_student_epoch1_sha256":digest(SOURCE/"exam-student/epoch-1.pt")}
    area = OUT
    factory = None
    evaluation_features = None
    if trajectory:
        from ..dec05_native_trajectory.inputs import expand
        from ..dec05_student_trajectory.cache import OUT as area
        from ..dec05_student_trajectory.inputs import attach_cached
        base_cfg = cfg
        attach_cached("train",data)
        cfg = replace(base_cfg,view=data.view)
        def factory():
            initial = Ranker(base_cfg)
            # Keep all old coordinates and the RNG stream used by the control.
            with torch.random.fork_rng(devices=[]):
                net,expanded = expand({"model":initial.state_dict()},base_cfg)
            if expanded!=cfg: raise ValueError("Incompatible expanded student")
            return net
        evaluation_features = attach_cached
        receipt["sequence_source_sha256"] = json.loads((area/"train.json").read_text())["sha256"]
        recv = {**recv,"sequence_cache":receipt["sequence_source_sha256"]}
    if five:
        from .extend import initialize
        area = initialize(area)
    area.mkdir(exist_ok=True,parents=True)
    (area/"inputs.json").write_text(json.dumps(receipt,indent=2)+"\n")
    experiment("exam-replica",data,meta,dict(roster=ids,prob=prob,adapted=np.arange(len(ids)),policy_fit_roster=len(roster)),
               data.view,cfg,TrainingRecipe.read(recipe_dir()/"student_wide.toml"),5 if five else 2,dev,SEED,area,bare,
               soft=torch.from_numpy(target).to(dev),teacher_record=recv,schedule_epochs=5,
               model_factory=factory,evaluation_features=evaluation_features)


def evaluate(trajectory=False):
    val,g,labels,test,keys,masks,_=split_data()
    sizes=val["M"].to_numpy()
    tn=test["M"].to_numpy()
    prior=SOURCE/"average-early"
    if json.loads((prior/"selection.json").read_text())["selected"]!="1+2":
        raise ValueError("The fixed original seed reference needs the mean of epochs 1 and 2")
    y,u,f=labels["target"].to_numpy(),val["user_id"].to_numpy(),val["feed_id"].to_numpy()
    result={"scope":"Each seed uses the same click and six-teacher targets and source roster. For both, average the first two epoch weights of the same five-epoch schedule.", "metrics":{}}
    area = OUT
    original_template = "early-{}.npy"
    if trajectory:
        from ..dec05_student_trajectory.cache import OUT as area
        prior = OUT/"exam-replica"
        original_template = "swa-{}.npy"
        result["scope"] = "One seed, the same base initialization and 427302 supervised slates. Compare 28 original inputs to those 28 plus six SASRec features. Average epoch 1 and 2 weights in each model."
    for mode in ("oof","temporal","test"):
        split="test" if mode=="test" else "val"
        n=tn if mode=="test" else sizes
        a=zscore(np.load(prior/original_template.format(split)),n)
        b=zscore(np.load(area/f"exam-replica/swa-{split}.npy"),n)
        both=.5*(a+b)
        inc=anchor("strict_cohort",mode,n)
        final=.875*inc+.125*zscore(both,n)
        if mode=="test":
            result["submission"]=blend.serialize_submission(area/"submission.parquet",final,keys,blend.TEMPLATE)
            break
        mask=masks["all" if mode=="oof" else "late"]
        predictions={"first":a,"replica":b,"equal":both,"anchor":inc,"fixed":final}
        part = {k:score(n,y,s)[mask] for k,s in predictions.items()}
        vals={}
        for k,s in predictions.items():
            obs,sig=scores.official_report(labels,s,val,g,{"held":mask})
            np.testing.assert_allclose(obs["held"],part[k].mean(),atol=2e-10,rtol=0.)
            vals[k]=obs["held"]
        for name,base in [("equal","first"),("equal","replica"),("fixed","anchor")]:
            vals[name+"_minus_"+base]=blend.pair(part[name],part[base],u[mask],f[mask])
        result["metrics"][mode]=vals
    result["scorer"]=sig
    (area/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory",action="store_true")
    option = parser.parse_args()
    area = OUT
    if option.trajectory:
        from ..dec05_student_trajectory.cache import OUT as area
    if not (area/"exam-replica/source.json").exists():
        train(option.trajectory)
    evaluate(option.trajectory)
