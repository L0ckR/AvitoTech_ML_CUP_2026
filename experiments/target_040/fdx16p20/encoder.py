"""Train or score one published encoder recipe on the local GPU."""
import argparse
from collections import deque
import fcntl
import gc
import json
from pathlib import Path
import re
import runpy
import sys
from time import monotonic
import tomllib

import numpy as np
import torch
from avito_ranker.features.trajectory_encoder import files, score, train
from avito_ranker.paths import root
from . import encoder_memory as memory
from .encoder_scoring import FeedChunk, stored_model, write_target
from .encoder_resume import NATIVE_SHA, Snapshots, resumable
from .storage import digest, save_tensor
from .configure import UPSTREAM


def write(path,record):
    temp=path.with_suffix(".partial.json")
    temp.write_text(json.dumps(record,indent=2)+"\n")
    temp.replace(path)


def transient_cuda_error(exc):
    message=str(exc).lower()
    return any(fragment in message for fragment in (
        "cuda error: unknown error","cuda out of memory","cuda error: out of memory",
        "cuda error: the launch timed out","cuda error: unspecified launch failure",
        "cuda-capable device is busy","cuda error: devices are busy or unavailable",
    ))


def train_one(name,recipe,directory,device):
    weights = files.checkpoint_file(name)
    receipt = directory/"complete.json"
    if weights.exists():
        if receipt.exists() and digest(weights)==json.loads(receipt.read_text())["weights_sha"]:
            return
        raise ValueError(f"Unverified existing encoder {weights}")
    corpus,variant = score.split_model_name(name)
    mark = monotonic()
    state = dict(model=name,step=0,torch_version=str(torch.__version__),cuda=torch.version.cuda,
                 pub_recipe_sha=digest(files.recipe_file()),memory_code_sha=digest(Path(memory.__file__)))

    def report(line):
        print(line,flush=True)
        with (directory/"train.log").open("a") as stream:
            stream.write(line+"\n")
        plan = re.search(r"([\d,]+) batches per epoch, ([\d,]+) steps",line)
        if plan:
            state["logical_steps"] = int(plan.group(2).replace(",",""))

    last = mark
    durations = deque(maxlen=20)
    def after_update(step,total):
        nonlocal last
        now = monotonic()
        state.update(step=step,logical_steps=total,last_step_seconds=round(now-last,3))
        if step>state["resumed_from"]+1:
            durations.append(now-last)
            state.update(timed_steps=len(durations),median_step_seconds=round(float(np.median(durations)),3))
        last = now
        if step-state["resumed_from"] <= 20 or step%20==0:
            state.update(seconds=round(now-mark,2),peak_cuda_reserved=torch.cuda.max_memory_reserved())
            write(directory/"progress.json",state)
        if step==state["resumed_from"]+1:
            report(f"First full-batch update of this run at step {step}, elapsed {state['seconds']} s")

    previous = weights.parent/"resume"/name
    pointer = weights.parent/"resume-native"/name if previous.is_symlink() else previous
    identity = dict(model=name,recipe=state["pub_recipe_sha"],trainer=NATIVE_SHA,torch=state["torch_version"])
    fallback=previous/"current.json" if pointer!=previous else None
    snapshots = Snapshots(pointer,identity,after_update,directory/"checkpoint-request",profile=True,fallback=fallback)
    start=snapshots.readable()
    state["resumed_from"] = json.loads(start.read_text())["step"] if start.exists() else 0
    state["step"] = state["resumed_from"]
    report(f"Starting {name} from checkpoint step {state['resumed_from']}")
    write(directory/"progress.json",state)
    with memory.offloaded(root()/"scratch"), resumable(snapshots):
        model = train.fit_encoder(corpus,variant,recipe,device,report)
    if state["step"]!=state["logical_steps"]:
        raise ValueError("The encoder has not received all published optimizer updates")
    weights.parent.mkdir(parents=True,exist_ok=True)
    temp = weights.with_suffix(".pt.partial")
    verified=save_tensor({"model":model.state_dict()},temp,root()/"scratch")
    state.update(weights_sha=verified or digest(temp),seconds=round(monotonic()-mark,2))
    temp.replace(weights)
    write(receipt,state)
    snapshots.retire()
    print(name,"complete",state,flush=True)


def score_one(name,recipe,directory,device):
    receipt = json.loads((directory/"complete.json").read_text())
    weights = files.checkpoint_file(name)
    if digest(weights)!=receipt["weights_sha"]:
        raise ValueError("Checkpoint changed since training")
    plan = runpy.run_path(str(UPSTREAM/"scripts/03_train_encoder.py"))["scoring_plan"](name,recipe["scoring"])
    corpus,variant = score.split_model_name(name)
    current = model = items = None
    for content,target,native_chunk in plan:
        proof = directory/f"{content}-{target}.json"
        paths = {k:files.score_file(content,target,name,k) for k in files.SCORE_KEYS}
        prior_hashes = None
        if proof.exists():
            stored = json.loads(proof.read_text())
            if receipt["weights_sha"]!=stored["weights_sha"] or set(stored["files"])!=set(paths):
                raise ValueError("A completed score target belongs to another model or has an incomplete roster")
            if stored["physical_feeds"]==native_chunk and stored.get("encoder_token_budget")==score.TOKEN_BUDGET:
                if any(digest(p)!=stored["files"][k] for k,p in paths.items()):
                    raise ValueError("A completed score target changed")
                continue
            prior_hashes=stored["files"]
        if current!=content:
            del items
            gc.collect()
            torch.cuda.empty_cache()
            items = memory.HostItems(device,corpus,recipe["model"]["min_item_count"],content,resident=True)
            if model is None:
                model = stored_model(weights,items.n_id,recipe,variant,device,copy_ids=True)
            current = content
        split,feed_ids=score.target_feeds(target,recipe["scoring"]["sample_feeds"])
        record = write_target(model,items,split,feed_ids,native_chunk,paths,prior_hashes)
        write(proof,dict(weights_sha=receipt["weights_sha"],**record))
        print(name,content,target,len(feed_ids),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("train","score"))
    p.add_argument("model",choices=[f"{c}_{v}" for c in ("all","no_test","window1","window2","window3") for v in files.VARIANTS])
    args=p.parse_args()
    folder=root()/"encoder"/args.model
    folder.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(8)
    recipe=tomllib.loads(files.recipe_file().read_text())
    with (folder/(args.action+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            (train_one if args.action=="train" else score_one)(args.model,recipe,folder,torch.device("cuda:0"))
        except RuntimeError as exc:
            if args.action!="train" or not transient_cuda_error(exc):
                raise
            print(f"CUDA interrupted {args.model}: {exc}",file=sys.stderr,flush=True)
            sys.exit(76)
