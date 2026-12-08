"""Build chronological ranker matrices and run the twelve native hard-label teacher members on Kaggle."""
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import time
import tomllib

from .configure import PROJECT,RUN,UPSTREAM
from .kaggle_continue import push
from .kaggle_inputs import write_json
from .kaggle_package import WORK,make
from .storage import digest,publish_file

PARTS=("early","window1","window2","window3","val","test")
VERIFIED=WORK/"verified-preparation"
LEDGER=WORK/"ranker-campaign.json"


def read(file):
    return json.loads(file.read_text())


def pinned(job):
    return job["ref"]+"/"+str(job["version"])


def fetch(api,job,folder,pattern):
    token=None
    while True:
        _,token=api.kernels_output(pinned(job),str(folder),file_pattern=pattern,quiet=True,force=True,
                                   page_token=token,page_size=100)
        if not token:
            return


def complete(api,job,ledger,ledger_file=LEDGER):
    status=api.kernels_status(pinned(job))
    if job.get("state")!=status.status.name:
        job["state"]=status.status.name
        write_json(ledger_file,ledger)
        print(pinned(job),job["state"],flush=True)
    if job["state"] not in ("COMPLETE","QUEUED","RUNNING"):
        raise RuntimeError(f"{pinned(job)} {job['state']}: {status.failure_message}")
    return job["state"]=="COMPLETE"


def request(api,stage,*,gpu,**kwargs):
    folder=make(stage,**kwargs)
    ref=read(folder/"kernel-metadata.json")["id"]
    version=push(api,folder,ref,gpu=gpu)
    return None if version is None else dict(ref=ref,version=version)


def collect_blocks(api,ledger):
    blocks=ledger["blocks"]
    features=read(WORK/"feature-campaign.json") if (WORK/"feature-campaign.json").exists() else {}
    early=Path(__file__).with_name("kaggle-ranker-early-replay.json")
    if early.exists() and "early" not in blocks:
        launch=read(WORK/"ranker-early-launch.json")
        receipt=VERIFIED/"ranker_block_early/ranker-block/fdx-ranker-block-early.json"
        evidence=read(early)
        if (evidence["kaggle"]!=pinned(launch) or evidence["receipt_sha256"]!=digest(receipt)
                or read(receipt)["sha256"]!=evidence["matrix_sha256"]):
            raise ValueError("The full initial train block differs from the native reference")
        blocks["early"]=dict(ref=launch["ref"],version=launch["version"],state="COMPLETE",receipt_sha256=digest(receipt))
        write_json(LEDGER,ledger)
    for part in PARTS[1:]:
        if not features.get(part,{}).get("verified") or blocks.get(part,{}).get("receipt_sha256"):
            continue
        parent=pinned(features[part])
        if part not in blocks:
            job=request(api,"ranker_block",target=part,parents=[parent],gpu=False)
            if job is None:
                continue
            blocks[part]=dict(**job,feature_parent=parent)
            write_json(LEDGER,ledger)
        job=blocks[part]
        if job["feature_parent"]!=parent:
            raise ValueError(f"Changed encoder predictions for {part}")
        if not complete(api,job,ledger):
            continue
        root=WORK/job["ref"].split("/")[1]
        fetch(api,job,root,rf"^ranker-block/(fdx-ranker-block-{part}\.json|{part}-probe\.npz)$")
        marker=root/"ranker-block"/("fdx-ranker-block-"+part+".json")
        data=read(marker)
        source=WORK/features[part]["ref"].split("/")[1]/"encoder-features"/("fdx-features-"+part+".json")
        common=[VERIFIED/"static_ranker/static-ranker/fdx-static-ranker.json",
                VERIFIED/"ranker_rounding/static-rounding/fdx-static-rounding.json",
                VERIFIED/"encoder_layout/encoder-layout/fdx-encoder-layout.json",source]
        if (data["parents"]!={p.name:digest(p) for p in common} or data["part"]!=part or
                data["end_row"]-data["first_row"]!=read(source)["rows"] or len(data["columns"])!=35
                or digest(marker.with_name(part+"-probe.npz"))!=data["probe_sha256"]):
            raise ValueError(f"Incorrect packed {part} ranker inputs")
        job["receipt_sha256"]=digest(marker)
        write_json(LEDGER,ledger)
    return all(blocks.get(part,{}).get("receipt_sha256") for part in PARTS)


def source_identity(member,record,recipe,ledger,folder):
    verified=read(VERIFIED/"ranker_check/fdx-ranker-check.json")
    native=verified["native_schedules"][member]
    identity=record["identity"]
    if (identity["member"]!=member or identity["seed"]!=recipe["seed"] or identity["steps"]!=native["steps"]
            or identity["author_record_sha256"]!=recipe["sha256"] or identity["plan_sha256"]!=native["plan_sha256"]
            or record.get("plan_sha256",native["plan_sha256"])!=native["plan_sha256"]):
        raise ValueError(f"Different native run or batch order for {member} in {folder}")
    for part in PARTS:
        if identity["data"].get("fdx-ranker-block-"+part+".json")!=ledger["blocks"][part]["receipt_sha256"]:
            raise ValueError(f"Different {member}/{part} inputs")


def transfer(source,dest,sha):
    file=dest if dest.is_file() else source
    if digest(file)!=sha:
        raise ValueError(f"Incorrect hosted file {file}")
    if file!=dest:
        publish_file(file,dest)


def collect_member(api,member,entry,job,recipe,ledger):
    root=WORK/job["ref"].split("/")[1]
    fetch(api,job,root,r"^fdx-(modern-teacher|ranker-progress)\.json$")
    final=root/"fdx-modern-teacher.json"
    if final.is_file():
        proof=read(final)
        source_identity(member,proof,recipe,ledger,root)
        expected={"runs/checkpoints/"+member+".pt",*("runs/predictions/nn_"+member+"_trainonly_"+s+".npy" for s in ("val","test"))}
        if (set(proof["files"])!=expected or proof["total_steps"]!=proof["identity"]["steps"]
                or not 0<proof["kept_step"]<=proof["total_steps"] or not 0<=proof["val_ndcg"]<=1):
            raise ValueError(f"Incomplete fitted teacher {member}")
        fetch(api,job,root,"^(?:"+"|".join(map(re.escape,sorted(expected)))+")$")
        for relative,sha in proof["files"].items():
            dest=RUN/"artifacts"/relative
            transfer(root/relative,dest,sha)
        entry["final"]=pinned(job)
        entry["final_sha256"]=digest(final)
        entry["val_ndcg"]=proof["val_ndcg"]
    else:
        progress=root/"fdx-ranker-progress.json"
        proof=read(progress)
        source_identity(member,proof,recipe,ledger,root)
        parent_step=entry["segments"][-2]["step"] if len(entry["segments"])>1 else 0
        if (proof["restored_step"]!=parent_step or not parent_step<proof["step"]<proof["total"]
                or proof["total"]!=proof["identity"]["steps"]):
            raise ValueError(f"Broken optimizer sequence for {member}")
        job["step"]=proof["step"]
        job["receipt_sha256"]=digest(progress)
    job["verified"]=True
    write_json(LEDGER,ledger)


def collect_dump(api,member,entry,recipe,ledger):
    job=entry["dump"]
    root=WORK/job["ref"].split("/")[1]
    fetch(api,job,root,r"^fdx-modern-dump\.json$")
    file=root/"fdx-modern-dump.json"
    proof=read(file)
    source_identity(member,proof,recipe,ledger,root)
    final=read(WORK/entry["final"].split("/")[1]/"fdx-modern-teacher.json")
    if (proof["rows"]!=246_745_836 or proof["parent_sha256"]!=entry["final_sha256"] or
            proof["checkpoint_sha256"]!=final["files"]["runs/checkpoints/"+member+".pt"]):
        raise ValueError(f"Different teacher dump for {member}")
    install_train_dump(api,job,root,member,proof["sha256"])
    job["verified"]=True
    job["receipt_sha256"]=digest(file)
    write_json(LEDGER,ledger)


def install_train_dump(api,job,root,member,sha):
    # The train-score vector is also needed by the local native mean11/mean25 assembler.
    cold=Path(tomllib.loads((RUN/"paths.toml").read_text())["encoder"]["corpus"]["all"]).parent/"member-train-scores"
    cold.mkdir(parents=True,exist_ok=True)
    target=cold/(member+".npy")
    if not target.exists():
        fetch(api,job,root,"^member-train-scores/"+re.escape(member)+r"\.npy$")
    transfer(root/"member-train-scores"/target.name,target,sha)
    local=RUN/"member-train-scores"/target.name
    local.parent.mkdir(parents=True,exist_ok=True)
    if not local.exists() and not local.is_symlink():
        local.symlink_to(target)
    if digest(local)!=sha:
        raise ValueError(f"Conflicting local train scores for {member}")


def dispatch(api):
    ledger=read(LEDGER) if LEDGER.exists() else {"blocks":{},"teachers":{}}
    if not LEDGER.exists():
        write_json(LEDGER,ledger)
    if not collect_blocks(api,ledger):
        return False
    checks=VERIFIED/"ranker_check/fdx-ranker-check.json"
    if not checks.exists() or not (RUN/"cpu/kaggle-encoder-features-train.json").exists():
        return False
    if not ledger.get("checked_full_inputs"):
        env=dict(os.environ,PYTHONPATH=str(UPSTREAM),AVITO_PATHS=str(RUN/"paths.toml"))
        subprocess.run([str(RUN/"locked-env/bin/python"),"-u","-m","experiments.target_040.fdx16p20.ranker_block_replay",
                        "complete-probes"],cwd=PROJECT,env=env,check=True)
        ledger["checked_full_inputs"]=digest(WORK/"ranker-input-probes.json")
        write_json(LEDGER,ledger)
    refs=[pinned(ledger["blocks"][part]) for part in PARTS]
    families=read(Path(__file__).with_name("teacher-student-lineage.json"))["teachers"]
    models=[m for m,record in families.items() if record["trainer"]=="scripts/04_train_member.py"]
    jobs=ledger["teachers"]
    can_request=True
    for member in sorted(models,key=lambda m:m not in jobs):
        entry=jobs.setdefault(member,{"segments":[]})
        if entry.get("dump",{}).get("verified"):
            continue
        if "final" in entry:
            if "dump" not in entry and can_request:
                job=request(api,"modern_dump",model=member,parents=[*refs,entry["final"]],gpu=True)
                if job:
                    entry["dump"]=job
                    write_json(LEDGER,ledger)
                else:
                    can_request=False
            if "dump" in entry and complete(api,entry["dump"],ledger):
                collect_dump(api,member,entry,families[member],ledger)
            continue
        runs=entry["segments"]
        if not runs or runs[-1].get("verified"):
            if not can_request:
                continue
            previous=[pinned(runs[-1])] if runs else []
            job=request(api,"modern_teacher",segment=len(runs)+1,model=member,parents=[*refs,*previous],gpu=True)
            if job is None:
                can_request=False
                continue
            runs.append(job)
            write_json(LEDGER,ledger)
        if complete(api,runs[-1],ledger):
            collect_member(api,member,entry,runs[-1],families[member],ledger)
    return all(jobs.get(m,{}).get("dump",{}).get("verified") for m in models)


if __name__=="__main__":
    from kaggle.api.kaggle_api_extended import KaggleApi
    from requests import RequestException
    with (WORK/"ranker-campaign.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        api=KaggleApi()
        api.authenticate()
        print("Watching official feature blocks for the twelve published hard-label teachers",flush=True)
        while True:
            try:
                if dispatch(api):
                    break
            except RequestException as exc:
                status=getattr(exc.response,"status_code",None)
                if status is not None and status<500 and status!=429:
                    raise
            time.sleep(120)
