"""Run the matched full-shard pilot, handing back CUDA every eight source shards."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time

from . import arm
from .. import evaluate as ev, train
from ..gpu_queue import lease


def ready(split,parts):
    from . import exposure
    while not all(exposure.ready(split,int(part)) for part in parts):
        time.sleep(5)


def call(task, *args):
    subprocess.run([sys.executable,"-u","-m",__package__+"."+task,*map(str,args)],check=True)


def score(device,step,split):
    from . import forecast
    for start in range(0,len(train.parts(split)),8):
        chunks=arm.folder(device)/f"{step}-{split}-blocks"
        if (chunks/f"{start:03d}.json").exists():
            continue
        ready(split,train.parts(split)[start:start+8])
        with lease(device):
            call("forecast","--device",device,"--step",step,"--split",split,"--start",start)
    forecast.combine(device,step,split)


def run(device):
    while not (arm.HERE/"exposure.py").exists():
        time.sleep(3)
    from . import evaluate
    out=arm.folder(device)
    out.mkdir(parents=True,exist_ok=True)
    baseline=arm.control(device)
    report=lambda **fields:ev.write_report(out/"queue.json",dict(pid=os.getpid(),device=device,**fields))
    with (out/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        full=json.loads((baseline/"progress.json").read_text())
        horizons=(2,) if device=="cpu" else (16,128)
        for end in horizons:
            local=arm.HERE/f"comparison-{device}-{end}.json"
            if not local.exists():
                saved=out/"progress.json"
                done=json.loads(saved.read_text())["index"] if saved.exists() else 0
                while done<end:
                    stop=min(done+8,end)
                    parts=[r["part"] for r in full["records"][done:stop]]
                    if len(parts)!=stop-done:
                        raise ValueError(f"Missing completed matched control for {done}:{stop}")
                    report(stage="waiting_for_train_inputs",start=done,stop=stop)
                    ready("train",parts)
                    report(stage="waiting_for_device",start=done,stop=stop)
                    with lease(device):
                        call("arm","--device",device,"--stop",stop)
                    done=json.loads(saved.read_text())["index"]
                    if done!=stop:raise ValueError("Incomplete training block")
                report(stage="validation",end=end)
                score(device,end,"val")
                result=evaluate.assess(device,end)
            else:
                result=json.loads(local.read_text())
            if result["eligible"]:
                report(stage="test",end=end)
                score(device,end,"test")
                evaluate.release(result)
        report(stage="complete",end=horizons[-1],comparisons=list(horizons))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device",choices=("cpu","cuda"),required=True)
    run(cli.parse_args().device)
