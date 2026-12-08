"""Continue the existing CUDA v9 through its registered ten-epoch schedule, one GPU lease per epoch."""
import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch

from . import learn
from .complement16 import check as complement
from .. import evaluate as ev
from ..gpu_queue import lease


NAME="v9-adam23-gpu"
JOB=learn.ROOT/NAME
FIRST=512
EPOCHS=10
EVAL_STEPS=(1024,2560,5120)
PILOT_SHA="84b63c843da489e7afbd4b20d1d24d1d3194b8f138286f45e25bf900e8e8e097"
RECIPE_SHA="ebd58c4ebba074ca4172d1d5d97f8a7d114c1677b9ea6e94e8a8d9340104f96b"
HERE=Path(__file__).resolve().parent
PLAN=HERE/"full-epochs.md"
STATUS=JOB/"full-epochs-status.json"


def read(path):
    return json.loads(path.read_text())


def stamp_json(payload):
    return hashlib.sha256((json.dumps(payload,indent=2,allow_nan=False)+"\n").encode()).hexdigest()


def load(path):
    return torch.load(path,map_location="cpu",weights_only=True)


def expected():
    args=SimpleNamespace(name=NAME,device="cuda",seed=23,epochs=EPOCHS,micro_slots=14_000,micro_feeds=128)
    recipe,plan=learn.protocol(args,learn.pair.excluded_buyers())
    if (stamp_json(recipe)!=RECIPE_SHA or len(plan)!=5120 or recipe["train_feeds_per_epoch"]!=3_144_052 or recipe["updates_per_epoch"]!=13_936
            or any(set(plan[i:i+512])!=set(range(512)) for i in range(0,len(plan),512))):
        raise ValueError("The registered v9 source schedule has changed")
    return recipe,plan


def state_check(state,recipe,plan):
    index=state["index"]
    records=state["records"]
    if state["recipe"]!=recipe or not 0<index<=len(plan) or len(records)!=index:
        raise ValueError("Checkpoint carries a different recipe or training prefix")
    reference={}
    step=0
    for j,(part,r) in enumerate(zip(plan[:index],records,strict=True),1):
        step+=r["updates"]
        if (r["index"]!=j or r["part"]!=part or r["step"]!=step or min(r["feeds"],r["candidates"],r["updates"])<1):
            raise ValueError("A native source shard or an optimizer update is missing")
        signature=tuple(r[k] for k in ("eligible_sha","donor_sha","native_keys_sha","feeds","candidates","updates"))
        if reference.setdefault(part,signature)!=signature:
            raise ValueError("A repeated shard has different feeds, donors or candidates")
        if j%FIRST==0:
            wave=records[j-FIRST:j]
            if (len({r["part"] for r in wave})!=FIRST or sum(r["feeds"] for r in wave)!=recipe["train_feeds_per_epoch"]
                    or sum(r["updates"] for r in wave)!=recipe["updates_per_epoch"]
                    or sum(r["candidates"] for r in wave)!=246_153_794):
                raise ValueError("Completed v9 epoch failed feed/step accounting")
    if step!=state["step"]:
        raise ValueError("Stored AdamW step does not match the actual source record")
    if index==len(plan) and Counter(r["part"] for r in records)!=Counter({p:EPOCHS for p in range(FIRST)}):
        raise ValueError("Each of the 512 source shards must be trained ten times")


def progress(state):
    return {k:state[k] for k in ("recipe","step","index","records")}


def published_pilot(step,recipe,plan):
    receipt=read(HERE/f"gpu-{step}.json")
    ck=JOB/f"{step}.pt"
    fp=ev.sha(ck)
    if receipt["weights_sha"]!=fp or (step==16 and fp!=PILOT_SHA):
        raise ValueError("The original pilot checkpoint has changed")
    state=load(ck)
    state_check(state,recipe,plan)
    expected_forecast=read(JOB/f"{step}-val.json")
    if (state["index"]!=step or receipt["training_receipt_sha"]!=stamp_json(progress(state))
            or receipt["metrics"]!=read(JOB/f"{step}-comparison.json") or receipt["metrics"]["v9"]!=expected_forecast
            or expected_forecast["ckpt_sha"]!=fp or expected_forecast["pred_sha"]!=ev.sha(JOB/f"{step}-val.parquet")):
        raise ValueError("Pilot training and validation receipts differ from the source milestone")
    return state


def check_optimizer(state):
    opt=state["optimizer"]
    slots=opt["state"]
    ids=[k for group in opt["param_groups"] for k in group["params"]]
    # Six original inactive layer-norm parameters have no AdamW moment tensors.
    inactive={53,54,88,89,99,100}
    if ([len(g["params"]) for g in opt["param_groups"]]!=[40,77] or sorted(ids)!=list(range(117))
            or set(slots)!=set(ids)-inactive or any(tuple(g["betas"])!=(.9,.98) for g in opt["param_groups"])
            or any(int(s["step"])!=state["step"] or s["exp_avg"].shape!=s["exp_avg_sq"].shape for s in slots.values())):
        raise ValueError("Missing or stale AdamW moment state")
    return len(slots)


@contextmanager
def lock(path):
    with path.open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def repair_boundary(state):
    """The native trainer atomically saves resume first; recover its matching derived files after interruption."""
    index=state["index"]
    if index%FIRST==0 and not (JOB/f"{index}.pt").is_file():
        learn.atomic_pt(JOB/f"{index}.pt",{k:v for k,v in state.items() if k!="optimizer"})
    record=progress(state)
    log=JOB/"progress.json"
    if not log.is_file() or ev.sha(log)!=stamp_json(record):
        ev.write_report(log,record)


def same_weights(left,right):
    return left.keys()==right.keys() and all(torch.equal(left[k],v) for k,v in right.items())


def ensure_anchor(state,anchor,recipe,plan):
    state_check(state,recipe,plan)
    check_optimizer(state)
    if state["index"]<anchor["index"] or state["records"][:anchor["index"]]!=anchor["records"]:
        raise ValueError("Active optimizer state is outside the original verified trajectory")
    if state["index"]==anchor["index"]:
        if not same_weights(state["model"],anchor["model"]):
            raise ValueError("Resume parameters differ from the validated start checkpoint")


def command(stage,step):
    cmd=["bash",str(HERE/"run_local.sh"),stage,"--name",NAME,"--device","cuda","--threads","2",
         "--micro-feeds","128","--micro-slots","14000","--cuda-memory-gib","10"]
    if stage=="learn":
        return [*cmd,"--seed","23","--epochs","10","--stop",str(step),"--context-prefetch","4"]
    if stage=="predict":
        return [*cmd,"--at",str(step),"--split","val","--compare"]
    raise ValueError(stage)


def status(phase,**fields):
    ev.write_report(STATUS,dict(phase=phase,unix_time=time.time(),pid=os.getpid(),protocol_sha=ev.sha(PLAN),**fields))


def epoch_checkpoint(end,recipe,plan,anchor):
    milestone=load(JOB/f"{end}.pt")
    state_check(milestone,recipe,plan)
    if milestone["index"]!=end or milestone["records"][:anchor["index"]]!=anchor["records"]:
        raise ValueError("Wrong epoch checkpoint or warm start")
    return milestone


def run_epoch(epoch,recipe,plan,anchor):
    end=epoch*FIRST
    output=JOB/f"full-epoch-{epoch:02d}.json"
    if output.is_file():
        saved=read(output)
        milestone=epoch_checkpoint(end,recipe,plan,anchor)
        invariant=dict(epoch=epoch,index=end,steps=milestone["step"],parent_512_sha=ev.sha(JOB/"512.pt"),
                       protocol_sha=ev.sha(PLAN),recipe_sha=stamp_json(recipe),weight_sha=ev.sha(JOB/f"{end}.pt"))
        if end in EVAL_STEPS:
            invariant.update(comparison_sha=ev.sha(complement.HERE/f"results-{end}.json"),val_pred_sha=ev.sha(JOB/f"{end}-val.parquet"))
        if any(saved.get(k)!=v for k,v in invariant.items()):
            raise ValueError(f"Previously reported epoch {epoch} changed")
        return saved
    status("awaiting_epoch_gpu",epoch=epoch,target=end)
    with lease("cuda"):
        with lock(JOB/"training.lock"):
            state=load(JOB/"resume.pt")
            ensure_anchor(state,anchor,recipe,plan)
            repair_boundary(state)
            start=state["index"]
        if start<end:
            status("training",epoch=epoch,start=start,target=end)
            started=time.monotonic()
            subprocess.run(command("learn",end),check=True)
            elapsed=time.monotonic()-started
        else:
            elapsed=0.
        with lock(JOB/"training.lock"):
            state=load(JOB/"resume.pt")
            ensure_anchor(state,anchor,recipe,plan)
            repair_boundary(state)
            if state["index"]<end:
                raise ValueError("Training stopped before the requested epoch boundary")
            milestone=epoch_checkpoint(end,recipe,plan,anchor)
            if state["records"][:end]!=milestone["records"] or (state["index"]==end and not same_weights(state["model"],milestone["model"])):
                raise ValueError("Milestone differs from the committed training state")
        if end in EVAL_STEPS:
            status("evaluating",epoch=epoch,target=end)
            subprocess.run(command("predict",end),check=True)
    # CPU-only numerical comparison uses the real issued graph200 and an unchanged weight.
    if end in EVAL_STEPS:
        complement.main(end)
    wave=milestone["records"][-FIRST:]
    out=dict(epoch=epoch,index=end,steps=milestone["step"],weight_sha=ev.sha(JOB/f"{end}.pt"),
             parent_512_sha=ev.sha(JOB/"512.pt"),protocol_sha=ev.sha(PLAN),recipe_sha=stamp_json(recipe),
             feeds=sum(r["feeds"] for r in wave),candidates=sum(r["candidates"] for r in wave),
             updates=sum(r["updates"] for r in wave),distinct_shards=len({r["part"] for r in wave}),
             last_training_invocation_wall_seconds=elapsed,last_training_invocation_shards=max(0,end-start),
             train_seconds=sum(r["train_seconds"] for r in wave),prepare_seconds=sum(r["prepare_seconds"] for r in wave),
             prefetch_wait_seconds=sum(r.get("context_prefetch_wait_seconds",0.) for r in wave))
    if end in EVAL_STEPS:
        comp_path=complement.HERE/f"results-{end}.json"
        scores=read(comp_path)
        if scores["issued200_sha"]!=complement.ISSUED_SHA or scores["weight"]!=1/8:
            raise ValueError("Unexpected validation comparison")
        out.update(full_val=read(JOB/f"{end}-comparison.json")["waves"]["all"]["native_v9"],
                   comparison_sha=ev.sha(comp_path),val_pred_sha=scores["native_prediction_sha"],
                   graph200_delta={w:scores["waves"][w]["real_vs_issued"]["delta"] for w in ("early","late")})
    ev.write_report(output,out)
    print("completed epoch",epoch,out,flush=True)
    return out


def audit():
    torch.set_num_threads(1)
    recipe,plan=expected()
    anchor=published_pilot(16,recipe,plan)
    actual=load(JOB/"resume.pt")
    ensure_anchor(actual,anchor,recipe,plan)
    complement_report=read(complement.HERE/"results.json")
    assert complement_report["issued200_sha"]==complement.ISSUED_SHA and complement_report["weight"]==.125
    invalid=dict(anchor,records=anchor["records"].copy())
    invalid["records"][-1]=dict(invalid["records"][-1],part=plan[0])
    try:
        state_check(invalid,recipe,plan)
    except ValueError:
        pass
    else:
        raise AssertionError("A repeated native source shard passed")
    with TemporaryDirectory() as sandbox:
        folder=Path(sandbox)
        with patch.dict(globals(),{"JOB":folder,"FIRST":16}):
            # Simulate interruption after the committed resume and before the auxiliary files.
            repair_boundary(anchor)
            repaired=load(folder/"16.pt")
            assert repaired["records"]==anchor["records"] and same_weights(repaired["model"],anchor["model"])
            first_fp=ev.sha(folder/"16.pt")
            repair_boundary(anchor)
            assert first_fp==ev.sha(folder/"16.pt") and ev.sha(folder/"progress.json")==stamp_json(progress(anchor))
            try:
                with lock(folder/"driver.lock"),lock(folder/"driver.lock"):
                    pass
            except BlockingIOError:
                pass
            else:
                raise AssertionError("Two drivers can acquire the same lease")
    note=dict(anchor_sha=PILOT_SHA,anchor=anchor["index"],current_index=actual["index"],
              optimizer_tensor_slots=check_optimizer(actual),current_optimizer_step=actual["step"],
              sha_expected_recipe=stamp_json(recipe),planned_shards=len(plan),planned_epochs=EPOCHS,
              unique_parts=len(set(plan)),visits_per_part=sorted(set(Counter(plan).values())),eligible_per_epoch=recipe["train_feeds_per_epoch"],
              total_updates=recipe["updates_per_epoch"]*EPOCHS,eval_steps=list(EVAL_STEPS),
              unchanged_blend_weight=complement_report["weight"],issued200_sha=complement.ISSUED_SHA,
              training_command=command("learn",1024),forecast_command=command("predict",1024),
              deliberate_wrong_order_rejected=True,boundary_repair_idempotent=True,duplicate_driver_rejected=True)
    ev.write_report(HERE/"full-epochs-audit.json",note)
    print(note,flush=True)


def main():
    torch.set_num_threads(1)
    with lock(JOB/"full-epochs.lock"):
        try:
            if not torch.cuda.is_available():
                raise RuntimeError("The local queue launcher has no CUDA access")
            recipe,plan=expected()
            original=published_pilot(16,recipe,plan)
            status("waiting_for_verified_512",witness=str(HERE/"gpu-512.json"))
            print("Waiting for verified gpu-512.json, no GPU acquired",flush=True)
            while not (HERE/"gpu-512.json").is_file():
                time.sleep(20)
            anchor=published_pilot(512,recipe,plan)
            if anchor["records"][:16]!=original["records"]:
                raise ValueError("First completed epoch differs from original seed-23 pilot")
            for epoch in range(2,EPOCHS+1):
                run_epoch(epoch,recipe,plan,anchor)
            final=epoch_checkpoint(5120,recipe,plan,anchor)
            last=load(JOB/"resume.pt")
            ensure_anchor(last,final,recipe,plan)
            counts=Counter(r["part"] for r in final["records"])
            status("complete",index=5120,optimizer_steps=final["step"],distinct_parts=len(counts),
                   visits_per_part=sorted(set(counts.values())),processed_eligible_feeds=sum(r["feeds"] for r in final["records"]),
                   terminal_weight_sha=ev.sha(JOB/"5120.pt"))
        except BaseException as error:
            status("interrupted",error=f"{type(error).__name__}: {error}")
            raise


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--audit",action="store_true",help="Only verify the actual pilot and schedule on CPU")
    if cli.parse_args().audit:
        audit()
    else:
        main()
