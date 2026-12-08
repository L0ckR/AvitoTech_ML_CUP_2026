"""Train the published hard-label FDX teachers and dump their full train predictions on Kaggle."""
import json
import os
from pathlib import Path
import shutil
import signal
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import numpy as np
import torch
from avito_ranker.data.flatten import read_flat
from avito_ranker.metrics import ndcg
from avito_ranker.model import load_ranker
from avito_ranker.paths import recipe_dir
from avito_ranker.training import train
from avito_ranker.training.predict import predict,save_scores

from .kaggle_ranker_runtime import bind_training_inputs,mounted,valid_scores
from .ranker_data import load_split
from .ranker_resume import EndSegment,RankerSnapshots,TRAINER_SHA,native_loop
from .storage import digest


def fitted(name,recipe,identity,parents,output,device,deadline):
    state=RankerSnapshots(output,identity,parents.get("fdx-ranker-progress.json"),
        stop_after=int(os.environ["FDX_MAX_STEPS"]) or None,deadline=deadline)
    signal.signal(signal.SIGTERM,lambda *_:setattr(state,"stop_requested",True))
    loop=native_loop(state)
    with patch.object(train,"load_split",load_split),patch.object(train,"_run_steps",loop):
        try:
            files=train.train_member(recipe,identity["seed"],name,out_dir=output/"runs",device=device)
        except EndSegment:
            return
    checkpoint=torch.load(files.checkpoint,map_location="cpu",weights_only=True)
    info=checkpoint["info"]
    if (info["name"]!=name or info["seed"]!=identity["seed"] or info["recipe"]!=recipe.settings()
            or info["total_steps"]!=train.run_length(recipe) or not recipe.select_from_step<=info["kept_step"]<=info["total_steps"]):
        raise ValueError("The teacher checkpoint is inconsistent with its native hard-label run")
    saved={files.checkpoint.relative_to(output).as_posix():digest(files.checkpoint)}
    from avito_ranker.data.flatten import read_feeds
    for split,file in files.predictions.items():
        table=read_feeds(split)
        scores=valid_scores(file,int(table["M"].to_numpy().sum(dtype=np.int64)))
        if split=="val":
            value=ndcg(scores,read_flat(split,"cand_target"),table["cand_off"].to_numpy(),table["M"].to_numpy())
            if abs(value-info["val_ndcg"])>1e-12:
                raise ValueError("The written validation predictions differ from the retained teacher")
        saved[file.relative_to(output).as_posix()]=digest(file)
    proof=dict(identity=identity,total_steps=info["total_steps"],kept_step=info["kept_step"],
               val_ndcg=info["val_ndcg"],holdout_ndcg=info["holdout_ndcg"],files=saved,plan_sha256=state.plan)
    (output/"fdx-modern-teacher.json").write_text(json.dumps(proof,indent=2)+"\n")
    print(f"Completed {name}, selected step {info['kept_step']}, validation {info['val_ndcg']:.8f}",flush=True)


def dump(name,identity,parent,output,device):
    marker=json.loads(parent.read_text())
    relative="runs/checkpoints/"+name+".pt"
    file=parent.parent/relative
    if marker["identity"]!=identity or digest(file)!=marker["files"][relative]:
        raise ValueError("Different selected teacher checkpoint")
    model=load_ranker(file,device)
    split=load_split("train",model.config.view,device)
    split.set_domain_mix(train.read_exploration_probability(split.feed_sizes))
    scores=predict(model,split,tf32=False)
    target=output/"member-train-scores"/(name+".npy")
    save_scores(target,scores)
    valid_scores(target,split.n_candidates)
    result=dict(identity=identity,checkpoint_sha256=marker["files"][relative],parent_sha256=digest(parent),
                rows=split.n_candidates,sha256=digest(target))
    (output/"fdx-modern-dump.json").write_text(json.dumps(result,indent=2)+"\n")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("The published teacher run requires its assigned GPU")
    start=time.monotonic()
    source=Path(os.environ["FDX_SOURCE"])
    output=Path("/kaggle/working")
    refs=json.loads(os.environ["FDX_RANKER_PARENTS"])
    parents=mounted(Path("/kaggle/input"),refs)
    name=os.environ["FDX_MODERN_MEMBER"]
    member=json.loads((source/"teacher-lineage.json").read_text())["teachers"][name]
    if member["trainer"]!="scripts/04_train_member.py":
        raise ValueError("Incorrect training implementation for this teacher")
    schedule=json.loads(parents["fdx-ranker-check.json"].read_text())["native_schedules"][name]
    if schedule["seed"]!=member["seed"]:
        raise ValueError("Different seed in the reference ranker schedule")
    identity=dict(member=name,seed=member["seed"],revision=os.environ["FDX_REVISION"],
                  plan_sha256=schedule["plan_sha256"],steps=schedule["steps"],
                  trainer_sha256=TRAINER_SHA,author_record_sha256=member["sha256"],
                  data={k:v for k,v in refs.items() if k not in ("fdx-modern-teacher.json","fdx-ranker-progress.json")})
    action=os.environ["FDX_MODERN_ACTION"]
    splits=("train",) if action=="modern_dump" else ("train","val","test")
    temp=max((p for p in (Path("/kaggle/temp"),Path("/tmp")) if p.is_dir()),key=lambda p:shutil.disk_usage(p).free)
    with TemporaryDirectory(dir=temp) as tmp:
        scratch=Path(tmp)
        bind_training_inputs(source,parents,scratch,splits)
        recipe=train.TrainingRecipe.read(recipe_dir()/member["recipe"])
        if recipe.teacher is not None or recipe.epochs!=member["epochs"]:
            raise ValueError("Different native teacher recipe")
        torch.set_num_threads(min(4,len(os.sched_getaffinity(0))))
        if action=="modern_teacher":
            fitted(name,recipe,identity,parents,output,torch.device("cuda:0"),start+10*3600)
        elif action=="modern_dump":
            dump(name,identity,parents["fdx-modern-teacher.json"],output,torch.device("cuda:0"))
        else:
            raise ValueError(f"Unknown teacher action {action}")


if __name__=="__main__":
    main()
