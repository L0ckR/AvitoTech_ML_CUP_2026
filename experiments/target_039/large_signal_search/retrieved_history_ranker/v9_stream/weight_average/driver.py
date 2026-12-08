"""Drain dense checkpoints and run matched CPU forecasts when a native endpoint is complete."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from argparse import Namespace
from pathlib import Path

from .. import predict
from . import collect, evaluate as study


def native_ready(end):
    return all((study.SOURCE/name).is_file() for name in
               (f"{end}.pt",f"{end}-val.json",f"{end}-val.parquet"))


def link_control(end):
    study.CPU_LAST.mkdir(exist_ok=True,parents=True)
    src = study.SOURCE/f"{end}.pt"
    dst = study.CPU_LAST/src.name
    try:
        os.link(src,dst)
    except FileExistsError:
        if not os.path.samefile(src,dst) and study.ev.sha(src)!=study.ev.sha(dst):
            raise ValueError("Existing CPU control is a different state") from None


def forecast(folder,end,split,checkpoint_sha):
    contract = study.cpu_contract(end,split,checkpoint_sha)
    settings = folder/f"{end}-{split}-cpu-settings.json"
    outputs = (folder/f"{end}-{split}.parquet",folder/f"{end}-{split}.json")
    if any(x.is_file() for x in outputs) and not settings.is_file():
        raise ValueError("Forecast exists without matched CPU settings")
    study.save(settings,contract)
    predict.run(Namespace(name=folder.name,at=end,split=split,device="cpu",threads=contract["threads"],
                          micro_slots=contract["micro_slots"],micro_feeds=contract["micro_feeds"],
                          cuda_memory_gib=None,context_cache=None,compare=False))


def check_last512():
    """Exercise the actual CPU predictor and cache with the archived first-epoch state."""
    import numpy as np

    end = 512
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="" or not native_ready(end):
        raise ValueError("The archived GPU last512 and CPU-only environment are required")
    link_control(end)
    checkpoint = study.ev.sha(study.SOURCE/f"{end}.pt")
    forecast(study.CPU_LAST,end,"val",checkpoint)
    keys,offsets = study.seed_pool.canonical("val")
    cpu,cpu_meta = study.raw(study.CPU_LAST,end,"val",keys,checkpoint,True)
    gpu,gpu_meta = study.against_swa.source(end,"val",keys)
    judge = study.ev.official_scorer()
    waves = {}
    with np.load(study.ev.DATA) as pack:
        for name in ("all","early","late"):
            take = np.ones(len(keys),bool) if name=="all" else np.repeat(pack[name],np.diff(offsets))
            f,i,y=(pack[k][take] for k in ("f","i","y"))
            scores=[study.ev.assess(x[take],f,i,y,judge) for x in (cpu,gpu)]
            waves[name]=dict(cpu=float(scores[0]["ndcg"].mean()),gpu=float(scores[1]["ndcg"].mean()),
                             cpu_versus_gpu=study.check.summary(*scores,y),feeds=len(scores[0]["ndcg"]))
    out=dict(smoke=True,description="Same genuine last state on CPU and GPU",
             rows=len(keys),distinct_feed_item_keys=len(keys),cpu=cpu_meta,gpu=gpu_meta,
             exact_float32_rows=int(np.equal(cpu.view("u4"),gpu.view("u4")).sum()),waves=waves)
    study.save(study.WORK/"last512-bf16-platform.json",out)
    print(json.dumps(out),flush=True)


def once(end):
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise ValueError("The driver requires CUDA_VISIBLE_DEVICES to be empty")
    study.WORK.mkdir(exist_ok=True,parents=True)
    with (study.WORK/f"evaluate-{end}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not collect.advance(end) or not native_ready(end):
            raise RuntimeError(f"Source and lineage are not ready at {end}")
        source = study.weights(end)
        link_control(end)
        forecast(study.AVERAGE,end,"val",source["mean_sha"])
        forecast(study.CPU_LAST,end,"val",source["last_sha"])
        study.choose(end)
        result = study.validate(end)
        if result["eligible"]:
            forecast(study.AVERAGE,end,"test",source["mean_sha"])
            study.release(end)
        print("complete",end,"weight",result["weight"],"eligible",result["eligible"],flush=True)


def completed(end):
    selection,verdict = study.receipts(end)
    if not verdict.exists():
        return False
    entry = study.read(verdict)
    if (entry["end"]!=end or entry["smoke"] or not selection.is_file()
            or entry["selection_sha"]!=study.ev.sha(selection) or entry["protocol_sha"]!=study.ev.sha(study.PROTOCOL)):
        raise ValueError("Different evaluation receipt")
    if not entry["eligible"]:
        return True
    test = study.HERE/f"test-{end}.json"
    if not test.exists():
        return False
    issued = study.read(test)
    return issued["validation_sha"]==study.ev.sha(verdict) and study.ev.sha(Path(issued["path"]))==issued["sha256"]


def monitor(seconds):
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="" or not 5<=seconds<=15:
        raise ValueError("Monitor requires hidden CUDA and a 5–15s poll interval")
    study.WORK.mkdir(exist_ok=True,parents=True)
    lock = (study.WORK/"driver.lock").open("a")
    with lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print("Monitor already running",flush=True)
            return
        ready, done = set(), set()
        worker = None
        active = None
        previous = None
        status_path = study.WORK/"status.json"
        try:
            while True:
                if worker and worker.poll() is not None:
                    if worker.returncode!=0 or not completed(active):
                        raise RuntimeError(f"CPU evaluation {active} failed, exit {worker.returncode}")
                    done.add(active)
                    active,worker = None,None
                for end in study.ENDS:
                    if end not in ready and collect.advance(end):
                        ready.add(end)
                    if end in ready and end not in done and active!=end and completed(end):
                        done.add(end)
                waiting = [end for end in study.ENDS if end in ready and end not in done and native_ready(end)]
                if worker is None and waiting:
                    active = waiting[0]
                    cmd = [sys.executable,"-u","-m",__spec__.name,"once","--end",str(active)]
                    worker = subprocess.Popen(cmd,stdin=subprocess.DEVNULL)
                state = dict(pid=os.getpid(),device="cpu",cuda_visible=os.environ["CUDA_VISIBLE_DEVICES"],
                             epochs=list(study.ENDS),ready_lineages=sorted(ready),complete=sorted(done),
                             evaluating=active,worker_pid=worker.pid if worker else None,
                             poll_seconds=seconds,protocol_sha=study.ev.sha(study.PROTOCOL))
                if state != previous:
                    study.ev.write_report(status_path,state)
                    print(json.dumps(state),flush=True)
                    previous = state
                if len(done)==len(study.ENDS):
                    return
                time.sleep(seconds)
        except Exception as err:
            study.ev.write_report(status_path,dict(pid=os.getpid(),error=repr(err),active=active,
                                                  worker=worker.pid if worker else None))
            raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("monitor","once","check-last512"))
    p.add_argument("--end",type=int,choices=study.ENDS)
    p.add_argument("--poll",type=int,default=8)
    args=p.parse_args()
    if args.stage=="monitor":
        monitor(args.poll)
    elif args.stage=="check-last512":
        check_last512()
    elif not args.end:
        p.error("--end is required for once")
    else:
        once(args.end)
