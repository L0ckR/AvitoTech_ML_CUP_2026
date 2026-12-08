"""Materialize the archived rankers' initial weights and their schedules on the official feeds."""
from contextlib import contextmanager
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import polars as pl
import torch
from avito_ranker.model.config import load_recipe
from avito_ranker import paths

from .kaggle_encoder_layout import verify_table
from .kaggle_ranker_runtime import mounted
from .legacy import legacy_column, recorded_args, trainer_module
from .ranker_pack import key
from .ranker_resume import plan_sha
from .storage import digest


TRAINERS={"lab/nn/train.py":"ec7e19015e275c5f35cd3aebe9f1f358ea2d957247f22237afc2597db87bd11b",
          "lab/nn_x/r6/train.py":"ce499aa3ebeae713a2ced6f89b5323ea325cf348163673e5c5139a9652266a99"}
ARCHIVE_MODULES=("common","model","data","metrics","cd_arms","cd_arms4")


@contextmanager
def family(source,trainer,work):
    file=source/trainer
    if digest(file)!=TRAINERS[trainer]:
        raise ValueError(f"Unexpected archived trainer {trainer}")
    old_path=list(sys.path)
    old_modules={name:sys.modules.pop(name) for name in ARCHIVE_MODULES if name in sys.modules}
    old_dir=Path.cwd()
    try:
        os.chdir(work)
        sys.path.insert(0,str(source/"lab/src"))
        module=trainer_module(file,force_host=True,release=source)
        if any(Path(sys.modules[n].__file__).resolve().parent!=file.parent for n in ("data","model","common")):
            raise ValueError("Archived training families have been mixed")
        torch.set_num_threads(min(4,len(os.sched_getaffinity(0))))
        yield module
    finally:
        os.chdir(old_dir)
        sys.path[:]=old_path
        for name in ARCHIVE_MODULES:
            sys.modules.pop(name,None)
        sys.modules.update(old_modules)


def tensor_sha(tensors):
    sha=hashlib.sha256()
    for name,value in tensors.items():
        tensor=value.detach().cpu().contiguous()
        sha.update(json.dumps([name,str(tensor.dtype),list(tensor.shape)]).encode())
        sha.update(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()).cast("B"))
    return sha.hexdigest()


class FeedMetadata:
    def __init__(self,table,view):
        self.n=len(table)
        self.M_np=table["M"].to_numpy().astype(np.int64)
        self.cand_off_np=table["cand_off"].to_numpy().astype(np.int64)
        self.view=view

    def attach_xt(self,names):
        if [key(legacy_column(n)) for n in names]!=[key(c) for c in self.view.columns]:
            raise ValueError("The archived feature preset differs from the packed full view")


def cpu_source(module):
    source=inspect.getsource(module.main)
    instruction='    dev = torch.device("cuda:0")'
    if source.count(instruction)!=1:
        raise ValueError("Unexpected device initialization in the archived trainer")
    return source.replace(instruction,'    dev = torch.device("cpu")')


def compiled(module,source,**updates):
    namespace={**vars(module),**updates}
    exec(compile(source,module.__file__,"exec"),namespace)
    return namespace["main"]


def schedule(module,metadata,source):
    # Execute the two original sections that choose feeds and build epoch batches.
    # Initialisation and feature statistics between them do not advance the batch generator.
    setup=source[:source.index("    if a.init:")]
    planning=source[source.index("    n_ep = math.ceil(a.epochs)"):source.index("    t_cool = ")]
    schedule_only=compiled(module,setup+planning+"    return feeds,hold,epoch_batches[0],all_batches,total\n",
                           SplitData=lambda *a,**k:metadata,Logger=lambda *_:lambda *_args:None)
    feeds,held,epoch,batches,total=schedule_only()
    first=np.concatenate(epoch)
    if not np.array_equal(np.sort(first),feeds) or np.intersect1d(held,feeds).size:
        raise ValueError("The archived first epoch lost a feed or includes the holdout")
    return dict(steps=total,steps_per_epoch=len(epoch),training_feeds=len(feeds),holdout_feeds=len(held),
                plan_sha256=plan_sha(batches),holdout_sha256=plan_sha([held]))


class SeedCaptured(Exception):
    pass


def initial_state(module,metadata,source,record,output):
    captured={}
    def capture(_split,_feeds,*,dense_fn):
        model=dense_fn.__self__
        captured.update(weights=model.state_dict(),cfg=model.cfg,cpu_rng=torch.get_rng_state())
        raise SeedCaptured
    enabled={c.file for c in metadata.view.columns}
    init=compiled(module,source,SplitData=lambda *a,**k:metadata,feat_exists=lambda split,n:n in enabled,
                  Logger=lambda *_:lambda *_args:None,feature_stats=capture)
    try:
        init()
    except SeedCaptured:
        pass
    else:
        raise ValueError("Did not observe the native ranker before dense normalization")
    name=record["args"]["variant"]
    state=captured["weights"]
    file=output/(name+".pt")
    torch.save(captured,file)
    saved=torch.load(file,map_location="cpu",weights_only=True)
    weight_sha=tensor_sha(state)
    if tensor_sha(saved["weights"])!=weight_sha or not torch.equal(saved["cpu_rng"],captured["cpu_rng"]):
        raise ValueError("Seed archive did not preserve the original integer RNG and model weights")
    return dict(file=file.name,sha256=digest(file),tensor_sha256=weight_sha,tensors=len(state),
                cpu_rng_sha256=tensor_sha({"rng":saved["cpu_rng"]}),architecture=saved["cfg"]["arch"],
                feature_columns=len(saved["cfg"]["xt_names"]))


def prepare(source,roster,table,probability,hold_sha,work,output):
    output.mkdir(parents=True,exist_ok=True)
    repo=work/"<repo>"
    probe=repo/"eda/labels_position/out/train_prandom.npz"
    probe.parent.mkdir(parents=True,exist_ok=True)
    probe.symlink_to(probability.resolve(strict=True))
    items={**roster["plateau_initializers"],**{m:r for m,r in roster["teachers"].items() if r["trainer"] in TRAINERS}}
    plans={}
    members={}
    for trainer in TRAINERS:
        with family(source,trainer,work) as module:
            metadata=FeedMetadata(table,load_recipe("full").view)
            metadata.batches=sys.modules["data"].SplitData.batches.__get__(metadata)
            body=cpu_source(module)
            for name,member in items.items():
                if member["trainer"]!=trainer:
                    continue
                log=source/member["path"]
                if digest(log)!=member["sha256"]:
                    raise ValueError(f"Different published arguments for {name}")
                record=json.loads(log.read_text())
                args=record["args"]
                argv=recorded_args(module,args)
                schedule_key=(trainer,json.dumps({k:v for k,v in args.items() if k not in ("variant","init")},sort_keys=True))
                with patch.object(sys,"argv",[str(source/trainer),*argv]):
                    if schedule_key not in plans:
                        plans[schedule_key]=schedule(module,metadata,body)
                    plan=plans[schedule_key]
                    if plan["steps"]!=record["history"][-1]["step"] or plan["holdout_sha256"]!=hold_sha:
                        raise ValueError(f"Archived step count or held-out feeds differ for {name}")
                    result=dict(seed=args["seed"],trainer=trainer,trainer_sha256=TRAINERS[trainer],
                                recorded_args_sha256=member["sha256"],**plan,
                                target_step=member.get("required_step",plan["steps"]))
                    if member.get("initializer"):
                        result.update(initializer=member["initializer"],initializer_step=member["initializer_step"])
                    else:
                        result["initial_state"]=initial_state(module,metadata,body,record,output)
                    members[name]=result
                    print(name,plan["steps"],result["target_step"],flush=True)
    if len(members)!=20 or sum("initial_state" in v for v in members.values())!=13:
        raise ValueError("Incomplete archived teacher and initializer roster")
    return members


def compare_seeds(local,hosted):
    """Check every real tensor and the complete feed order across the two independent executions."""
    documents=[json.loads((folder/"fdx-legacy-seeds.json").read_text()) for folder in (local,hosted)]
    left,right=(doc["members"] for doc in documents)
    if left.keys()!=right.keys() or len(left)!=20:
        raise ValueError("Different member sets in local and hosted schedules")
    count=tensors=0
    for name in left:
        a,b=dict(left[name]),dict(right[name])
        seed1,seed2=a.pop("initial_state",None),b.pop("initial_state",None)
        if a!=b or (seed1 is None)!=(seed2 is None):
            raise ValueError(f"Different official schedule or ancestor for {name}")
        if seed1 is None:
            continue
        states=[]
        for seed,directory in ((seed1,local),(seed2,hosted)):
            file=directory/seed["file"]
            if file.name!=name+".pt" or digest(file)!=seed["sha256"]:
                raise ValueError(f"Incomplete initial weights for {name}")
            obj=torch.load(file,map_location="cpu",weights_only=True)
            if (tensor_sha(obj["weights"])!=seed["tensor_sha256"] or len(obj["weights"])!=seed["tensors"] or
                    tensor_sha({"rng":obj["cpu_rng"]})!=seed["cpu_rng_sha256"]):
                raise ValueError(f"Different tensors or RNG in the saved {name}")
            states.append(obj)
        l,r=states
        if (l["cfg"]!=r["cfg"] or not torch.equal(l["cpu_rng"],r["cpu_rng"]) or l["weights"].keys()!=r["weights"].keys()
                or any(not torch.equal(v,r["weights"][k]) for k,v in l["weights"].items())):
            raise ValueError(f"Different native seed state for {name}")
        tensors+=len(l["weights"])
        count+=1
    return dict(members=len(left),distinct_feed_plans=len({v["plan_sha256"] for v in left.values()}),
                initial_models=count,matching_tensors=tensors,matching_cpu_rng_states=count,
                training_feeds=next(iter(left.values()))["training_feeds"],
                held_out_feeds=next(iter(left.values()))["holdout_feeds"],
                training_updates_required=sum(v["target_step"] for v in left.values()),
                local_torch=documents[0]["torch"],hosted_torch=documents[1]["torch"],
                hosted_manifest_sha256=digest(hosted/"fdx-legacy-seeds.json"))


def main():
    source=Path(os.environ["FDX_SOURCE"])
    parents=mounted(Path("/kaggle/input"),json.loads(os.environ["FDX_LEGACY_PARENTS"]))
    trajectory=parents["fdx-trajectory-flat.json"]
    table=pl.read_parquet(trajectory.parent/"train/feeds.parquet")
    verify_table(table,json.loads(trajectory.read_text())["train"])
    mark=parents["exploration-complete.json"]
    probability=mark.with_name("train_prandom.npz")
    if digest(probability)!=json.loads(mark.read_text())["sha256"]:
        raise ValueError("Different fitted exploration probabilities")
    control=json.loads(parents["fdx-ranker-check.json"].read_text())["native_schedules"]
    hold={v["holdout_sha256"] for v in control.values()}
    if len(hold)!=1:
        raise ValueError("Inconsistent packaged teacher holdouts")
    with TemporaryDirectory() as tmp:
        work=Path(tmp)
        config=work/"paths.toml"
        config.write_text("[configs]\nrecipes = "+json.dumps(str(source/"configs/recipes"))+"\n")
        os.environ["AVITO_PATHS"]=str(config)
        paths._table.cache_clear()
        output=Path("/kaggle/working/legacy-seeds")
        members=prepare(source,json.loads((source/"teacher-lineage.json").read_text()),table,probability,hold.pop(),work,output)
    proof=dict(members=members,torch=str(torch.__version__),parents={name:digest(file) for name,file in parents.items()})
    (output/"fdx-legacy-seeds.json").write_text(json.dumps(proof,indent=2)+"\n")


if __name__=="__main__":
    main()
