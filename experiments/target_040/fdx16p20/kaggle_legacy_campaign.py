"""Continue the seven native plateau checkpoints and thirteen archived teachers on Kaggle."""
import fcntl
from pathlib import Path
import re
import time

from .configure import REVISION,RUN
from .kaggle_inputs import write_json
from .kaggle_package import WORK
from .kaggle_ranker_campaign import (LEDGER as RANKER_LEDGER,PARTS,VERIFIED,complete,fetch,install_train_dump,pinned,
                                      read,request,transfer)
from .storage import digest

LEDGER=WORK/"legacy-teacher-campaign.json"
SEEDS=VERIFIED/"legacy_seeds/legacy-seeds/fdx-legacy-seeds.json"
CHECK=VERIFIED/"legacy_check/fdx-legacy-check.json"


def verify_identity(proof,name,seed,blocks,ancestor):
    expected=dict(member=name,seed=seed["seed"],revision=REVISION,steps=seed["steps"],target_step=seed["target_step"],
                  author_record_sha256=seed["recorded_args_sha256"],trainer_sha256=seed["trainer_sha256"],
                  plan_sha256=seed["plan_sha256"])
    identity=dict(proof["identity"])
    data=identity.pop("data")
    if identity!=expected:
        raise ValueError(f"Different archived run or feed sequence for {name}")
    required={"fdx-ranker-block-"+part+".json":blocks[part]["receipt_sha256"] for part in PARTS}
    markers=[SEEDS,CHECK,next((WORK/"trajectory-receipt").rglob("fdx-trajectory-flat.json")),
             next((VERIFIED/"ranker_inputs").rglob("fdx-ranker-inputs.json")),WORK/"exploration-result/exploration-complete.json"]
    required.update({f.name:digest(f) for f in markers})
    if ancestor is not None:
        required["fdx-legacy-initializer.json"]=ancestor["final_sha256"]
    if data!=required:
        raise ValueError(f"Different training features or warm start for {name}")


def collect_fit(api,name,seed,entry,blocks,ancestor):
    jobs=entry["segments"]
    job=jobs[-1]
    root=WORK/job["ref"].split("/")[1]
    plateau=seed["target_step"]<seed["steps"]
    marker="fdx-legacy-initializer.json" if plateau else "fdx-legacy-teacher.json"
    fetch(api,job,root,"^(?:"+re.escape(marker)+r"|fdx-legacy-progress\.json)$")
    final=root/marker
    previous=jobs[-2]["step"] if len(jobs)>1 else 0
    if not final.exists():
        file=root/"fdx-legacy-progress.json"
        progress=read(file)
        verify_identity(progress,name,seed,blocks,ancestor)
        if (progress["restored_step"]!=previous or not previous<progress["step"]<seed["target_step"]
                or progress["file"]!=f"legacy-step-{progress['step']}.pt" or not re.fullmatch("[0-9a-f]{64}",progress["sha256"])):
            raise ValueError(f"Invalid continuation step for {name}")
        job.update(step=progress["step"],receipt_sha256=digest(file),verified=True)
        return
    proof=read(final)
    verify_identity(proof,name,seed,blocks,ancestor)
    tree=RUN/"legacy-tree"
    if plateau:
        dest=tree/"nn/ckpt"/f"{name}@{seed['target_step']}.pt"
        expected={"legacy-runs/ckpt/"+dest.name:dest}
        hashes={proof["file"]:proof["sha256"]}
        if (proof["step"]!=seed["target_step"] or not 0<=proof["val_ndcg"]<=1 or
                not 0<=proof["holdout_ndcg"]<=1 or not re.fullmatch("[0-9a-f]{64}",proof["tensor_sha256"])):
            raise ValueError(f"Incorrect retained initializer for {name}")
    else:
        model_dir=tree/("nn_x/r6" if seed["trainer"]=="lab/nn_x/r6/train.py" else "nn")
        # The older lab/nn/common.py writes predictions under <repo>/preds.
        preds=model_dir/"preds" if seed["trainer"]=="lab/nn_x/r6/train.py" else tree/"preds"
        expected={"legacy-runs/ckpt/"+name+".pt":model_dir/"ckpt"/(name+".pt")}
        for split in ("val","test"):
            filename=f"nn_{name}_trainonly_{split}.npy"
            expected["legacy-runs/preds/"+filename]=preds/filename
        hashes=proof["files"]
        if proof["total_steps"]!=seed["target_step"] or not 0<proof["kept_step"]<=proof["total_steps"] or not 0<=proof["val_ndcg"]<=1:
            raise ValueError(f"Missing native evaluation, selection or weights for {name}")
    if hashes.keys()!=expected.keys():
        raise ValueError(f"Incomplete archived files for {name}")
    missing=[k for k in hashes if not expected[k].is_file()]
    if missing:
        fetch(api,job,root,"^(?:"+"|".join(map(re.escape,missing))+")$")
    for relative,sha in hashes.items():
        transfer(root/relative,expected[relative],sha)
    entry.update(final=pinned(job),final_sha256=digest(final),val_ndcg=proof["val_ndcg"])
    job.update(verified=True,step=seed["target_step"])


def collect_dump(api,name,seed,entry,blocks,ancestor):
    job=entry["dump"]
    root=WORK/job["ref"].split("/")[1]
    fetch(api,job,root,r"^fdx-legacy-dump\.json$")
    file=root/"fdx-legacy-dump.json"
    proof=read(file)
    verify_identity(proof,name,seed,blocks,ancestor)
    parent=read(WORK/entry["final"].split("/")[1]/"fdx-legacy-teacher.json")
    if (proof["rows"]!=246_745_836 or proof["parent_sha256"]!=entry["final_sha256"]
            or proof["checkpoint_sha256"]!=parent["files"]["legacy-runs/ckpt/"+name+".pt"]):
        raise ValueError(f"Different trained teacher in the dump for {name}")
    install_train_dump(api,job,root,name,proof["sha256"])
    job.update(verified=True,receipt_sha256=digest(file))


def dispatch(api):
    ledger=read(LEDGER) if LEDGER.is_file() else {"members":{}}
    if not LEDGER.is_file():
        write_json(LEDGER,ledger)
    prepared=read(RANKER_LEDGER) if RANKER_LEDGER.exists() else {}
    if not prepared.get("checked_full_inputs") or not CHECK.is_file() or not SEEDS.is_file():
        return False
    blocks=prepared["blocks"]
    refs=[pinned(blocks[part]) for part in PARTS]
    verified=read(Path(__file__).with_name("kaggle-legacy-seeds-replay.json"))
    checked=read(Path(__file__).with_name("kaggle-legacy-check-replay.json"))
    if digest(SEEDS)!=verified["hosted_manifest_sha256"] or digest(CHECK)!=checked["hosted_manifest_sha256"]:
        raise ValueError("Different collected seeds or archived training control")
    roster=read(SEEDS)["members"]
    entries=ledger["members"]
    finished=0
    capacity=True
    for name,seed in roster.items():
        entry=entries.setdefault(name,{"segments":[]})
        plateau=seed["target_step"]<seed["steps"]
        if (plateau and "final" in entry) or entry.get("dump",{}).get("verified"):
            finished+=1
            continue
        ancestor=entries.get(seed.get("initializer"))
        if "initializer" in seed and (ancestor is None or "final" not in ancestor):
            continue
        parents=[*refs,ancestor["final"]] if ancestor else refs
        if "final" in entry:
            if "dump" not in entry and capacity:
                job=request(api,"legacy_dump",model=name,parents=[*parents,entry["final"]],gpu=True)
                if job is None:
                    capacity=False
                else:
                    entry["dump"]=job
                    write_json(LEDGER,ledger)
            if "dump" in entry and complete(api,entry["dump"],ledger,LEDGER):
                collect_dump(api,name,seed,entry,blocks,ancestor)
                write_json(LEDGER,ledger)
            continue
        runs=entry["segments"]
        if not runs or runs[-1].get("verified"):
            if not capacity:
                continue
            predecessor=[pinned(runs[-1])] if runs else []
            job=request(api,"legacy_teacher",model=name,segment=len(runs)+1,parents=[*parents,*predecessor],gpu=True)
            if job is None:
                capacity=False
                continue
            runs.append(job)
            write_json(LEDGER,ledger)
        if complete(api,runs[-1],ledger,LEDGER):
            collect_fit(api,name,seed,entry,blocks,ancestor)
            write_json(LEDGER,ledger)
    return finished==len(roster)


if __name__=="__main__":
    from kaggle.api.kaggle_api_extended import KaggleApi
    from requests import RequestException
    with (WORK/"legacy-teacher-campaign.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        api=KaggleApi()
        api.authenticate()
        print("Waiting for complete candidate matrices for 7 plateau runs and 13 archived teachers",flush=True)
        while True:
            try:
                if dispatch(api):
                    break
            except RequestException as exc:
                status=getattr(exc.response,"status_code",None)
                if status is not None and status<500 and status!=429:
                    raise
            time.sleep(120)
