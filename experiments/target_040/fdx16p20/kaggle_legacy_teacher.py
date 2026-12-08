"""Run the archived plateau, GRU and R6 teacher jobs from pinned source and official inputs."""
import importlib
import json
import os
from pathlib import Path
import runpy
import shutil
import signal
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds,read_flat
from avito_ranker.metrics import ndcg
from avito_ranker.model.blocks import tf32_matmul
from avito_ranker.model.config import load_recipe

from .kaggle_legacy_seeds import family,tensor_sha
from .kaggle_ranker_runtime import bind,bind_training_inputs,mounted,valid_scores
from .legacy import PlateauSaved,bounded_class,recorded_args,training_arguments
from .legacy_resume import ArchivedSnapshots,continued_main
from .ranker_blocks import make_view
from .ranker_resume import EndSegment
from .storage import digest


def write_record(file,data):
    file.write_text(json.dumps(data,indent=2)+"\n")


def checked_initializer(marker,seed,tree):
    ancestor=seed["initializer"]
    step=seed["initializer_step"]
    proof=json.loads(marker.read_text())
    ident=proof["identity"]
    filename=f"{ancestor}@{step}.pt"
    src=marker.parent/"legacy-runs/ckpt"/filename
    if (ident["member"]!=ancestor or proof["step"]!=step or ident["target_step"]!=step
            or proof["file"]!="legacy-runs/ckpt/"+filename or digest(src)!=proof["sha256"]):
        raise ValueError("The R6 parent is not the required plateau checkpoint")
    ck=torch.load(src,map_location="cpu",weights_only=True)
    if ck["args"]["variant"]!=ancestor or ck["step"]!=step or tensor_sha(ck["state_dict"])!=proof["tensor_sha256"]:
        raise ValueError("Incorrect weights at the parent plateau")
    bind(src,tree/"nn/ckpt"/filename)


def verify_seed(path,record,native_stats):
    if digest(path)!=record["sha256"]:
        raise ValueError("Different archived initial model")
    saved=torch.load(path,map_location="cpu",weights_only=True)
    def feature_stats(split,feeds,*,dense_fn):
        model=dense_fn.__self__
        if (model.cfg!=saved["cfg"] or tensor_sha(model.state_dict())!=record["tensor_sha256"] or
                not torch.equal(saved["cpu_rng"],torch.get_rng_state())):
            raise ValueError("GPU run started from a different native CPU initialization")
        return native_stats(split,feeds,dense_fn=dense_fn)
    return feature_stats


def fit(source,work,parents,mappings,member,seed,identity,output,deadline):
    name=identity["member"]
    tree=work/"<repo>"
    if "initializer" in seed:
        checked_initializer(parents["fdx-legacy-initializer.json"],seed,tree)
    stats=ArchivedSnapshots(output,identity,parents.get("fdx-legacy-progress.json"),
            stop_after=int(os.environ["FDX_MAX_STEPS"]) or None,deadline=deadline)
    signal.signal(signal.SIGTERM,lambda *_:setattr(stats,"stop_requested",True))
    # Opening all six complete matrices also checks their SHA and every official candidate offset.
    view=load_recipe("full").view
    available={}
    for split,entries in mappings.items():
        inputs=make_view(split,entries,view.columns,"cpu")
        if inputs.shape[1]!=len(view.columns):
            raise ValueError(f"Incorrect packed feature view for {split}")
        available[split]={c.file for c in view.columns}
    file=source/member["path"]
    if digest(file)!=member["sha256"]:
        raise ValueError("Archived teacher arguments changed")
    with family(source,member["trainer"],work) as module:
        args=recorded_args(module,json.loads(file.read_text())["args"])
        args=training_arguments(args,member,tree)
        updates=dict(feat_exists=lambda split,n:n in available[split])
        if "initial_state" in seed:
            state=seed["initial_state"]
            path=parents["fdx-legacy-seeds.json"].with_name(state["file"])
            updates["feature_stats"]=verify_seed(path,state,module.feature_stats)
        with patch.object(sys,"argv",[str(source/member["trainer"]),*args]):
            try:
                continued_main(module,stats,**updates)()
            except EndSegment:
                return
            except PlateauSaved:
                step=identity["target_step"]
                if step!=member.get("required_step") or step>=identity["steps"]:
                    raise ValueError("Unexpected plateau boundary")
                filename=f"{name}@{step}.pt"
                ck_file=module.CKPT/filename
                ck=torch.load(ck_file,map_location="cpu",weights_only=True)
                if ck["step"]!=step or ck["args"]["variant"]!=name:
                    raise ValueError("The native trainer did not produce the required snapshot")
                dest=output/"legacy-runs/ckpt"/filename
                bind(ck_file,dest,copy=True)
                write_record(output/"fdx-legacy-initializer.json",
                    dict(identity=identity,step=step,val_ndcg=ck["val_ndcg"],holdout_ndcg=ck["holdout_ndcg"],
                         file=dest.relative_to(output).as_posix(),sha256=digest(dest),tensor_sha256=tensor_sha(ck["state_dict"])))
                return
        log=json.loads((module.LOGS/(name+".json")).read_text())
        if (log["history"][-1]["step"]!=identity["steps"] or log["best_step"] not in [h["step"] for h in log["history"]]
                or log["args"]["variant"]!=name):
            raise ValueError("Incomplete archived training or selected checkpoint")
        ck_file=module.CKPT/(name+".pt")
        ck=torch.load(ck_file,map_location="cpu",weights_only=True)
        if ck["args"]!=log["args"]:
            raise ValueError("Retained checkpoint came from a different teacher")
        files=[(ck_file,output/"legacy-runs/ckpt"/ck_file.name)]
        for split in ("val","test"):
            table=read_feeds(split)
            file=module.PREDS/f"nn_{name}_trainonly_{split}.npy"
            scores=valid_scores(file,int(table["M"].to_numpy().sum(dtype=np.int64)))
            if split=="val":
                measured=ndcg(scores,read_flat(split,"cand_target"),table["cand_off"].to_numpy(),table["M"].to_numpy())
                if abs(measured-log["val_ndcg"])>1e-12:
                    raise ValueError("Archived checkpoint and independently scored validation disagree")
            files.append((file,output/"legacy-runs/preds"/file.name))
        saved={}
        for src,dest in files:
            bind(src,dest,copy=True)
            saved[dest.relative_to(output).as_posix()]=digest(dest)
        write_record(output/"fdx-legacy-teacher.json",dict(identity=identity,total_steps=log["history"][-1]["step"],
            kept_step=log["best_step"],val_ndcg=log["val_ndcg"],files=saved,tensor_sha256=tensor_sha(ck["state_dict"])))


def dump(source,work,parent,identity,output):
    proof=json.loads(parent.read_text())
    name=identity["member"]
    rel="legacy-runs/ckpt/"+name+".pt"
    file=parent.parent/rel
    if proof["identity"]!=identity or digest(file)!=proof["files"][rel]:
        raise ValueError("Different archived teacher requested for distillation")
    # The author's teacher dumper imports the shared w5 model, including for r6 checkpoints.
    old_dir=Path.cwd()
    try:
        os.chdir(work)
        (work/"out").mkdir()
        sys.path[:0]=[str(source/"lab/nn_x/w5"),str(source/"lab/src")]
        data=importlib.import_module("data")
        script=source/"lab/nn_x/w12/kd/dump_teacher.py"
        with (patch.object(data,"SplitData",bounded_class(data.SplitData,force_host=True)),
              patch.object(sys,"argv",[str(script),name,str(file)]),tf32_matmul(False)):
            runpy.run_path(str(script),run_name="__main__")
        if (work/"out"/f"teacher_{name}.n").read_text()!="1":
            raise ValueError("The official dump did not score exactly one trained teacher")
        table=read_feeds("train")
        rows=int(table["M"].to_numpy().sum(dtype=np.int64))
        src=work/"out"/f"teacher_{name}.npy"
        valid_scores(src,rows)
        target=output/"member-train-scores"/(name+".npy")
        bind(src,target,copy=True)
        write_record(output/"fdx-legacy-dump.json",dict(identity=identity,rows=rows,sha256=digest(target),
            checkpoint_sha256=proof["files"][rel],parent_sha256=digest(parent)))
    finally:
        os.chdir(old_dir)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("The archived trainer requires its assigned GPU")
    deadline=time.monotonic()+10*3600
    source=Path(os.environ["FDX_SOURCE"])
    output=Path("/kaggle/working")
    refs=json.loads(os.environ["FDX_RANKER_PARENTS"])
    parents=mounted(Path("/kaggle/input"),refs)
    name=os.environ["FDX_LEGACY_MEMBER"]
    action=os.environ["FDX_LEGACY_ACTION"]
    lineage=json.loads((source/"teacher-lineage.json").read_text())
    member={**lineage["teachers"],**lineage["plateau_initializers"]}[name]
    seed=json.loads(parents["fdx-legacy-seeds.json"].read_text())["members"][name]
    if member["sha256"]!=seed["recorded_args_sha256"] or member["seed"]!=seed["seed"] or member["trainer"]!=seed["trainer"]:
        raise ValueError("Different held-out run or archived training arguments")
    identity=dict(member=name,seed=seed["seed"],revision=os.environ["FDX_REVISION"],steps=seed["steps"],
        target_step=seed["target_step"],trainer_sha256=seed["trainer_sha256"],author_record_sha256=member["sha256"],
        plan_sha256=seed["plan_sha256"],data={k:v for k,v in refs.items()
            if k not in ("fdx-legacy-progress.json","fdx-legacy-teacher.json")})
    splits=("train",) if action=="legacy_dump" else ("train","val","test")
    temp=max((p for p in (Path("/kaggle/temp"),Path("/tmp")) if p.is_dir()),key=lambda p:shutil.disk_usage(p).free)
    with TemporaryDirectory(dir=temp) as tmp:
        work=Path(tmp)
        mappings=bind_training_inputs(source,parents,work,splits)
        bind(parents["exploration-complete.json"].with_name("train_prandom.npz"),
             work/"<repo>/eda/labels_position/out/train_prandom.npz")
        if action=="legacy_teacher":
            fit(source,work,parents,mappings,member,seed,identity,output,deadline)
        elif action=="legacy_dump":
            dump(source,work,parents["fdx-legacy-teacher.json"],identity,output)
        else:
            raise ValueError(f"Unknown archived teacher stage {action}")


if __name__=="__main__":
    main()
