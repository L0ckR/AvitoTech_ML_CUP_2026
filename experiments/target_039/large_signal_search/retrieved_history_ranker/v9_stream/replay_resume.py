"""Replay the second complete pilot shard from the saved first-shard AdamW checkpoint."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from . import learn
from .. import evaluate as ev
from ..performance_audit.muon_replay import compare


def check(name,anchor=None):
    ref=learn.ROOT/name
    start=Path(anchor) if anchor else ref/"pilot-first-resume.pt"
    first=torch.load(start,weights_only=True,map_location="cpu")
    ending=torch.load(ref/"resume.pt",weights_only=True,map_location="cpu")
    if first["index"]!=1 or ending["index"]!=2 or first["recipe"]!=ending["recipe"]:
        raise ValueError("Need consecutive checkpoints of the same two-shard pilot")
    c=first["recipe"]
    with TemporaryDirectory(dir=learn.ROOT,prefix="resume-replay-") as f:
        folder=Path(f)
        os.link(start,folder/"resume.pt")
        args=SimpleNamespace(name=folder.name,seed=c["seed"],epochs=c["epochs"],stop=2,device="cpu",threads=2,
                             micro_slots=c["micro_slots"],micro_feeds=c["micro_feeds"],fetch_source=False,
                             build_missing=False)
        learn.run(args)
        actual=torch.load(folder/"resume.pt",weights_only=True,map_location="cpu")
        model_same=compare(ending["model"],actual["model"])
        optimizer_same=compare(ending["optimizer"],actual["optimizer"])
        last,repeat=ending["records"][-1],actual["records"][-1]
        fields=set(last)-{"train_seconds","prepare_seconds"}
        record_same=all(last[k]==repeat[k] for k in fields)
        if not (model_same and optimizer_same and record_same and ending["step"]==actual["step"]):
            raise ValueError("Resuming the complete second shard changed the training trajectory")
    result=dict(first_sha=ev.sha(start),terminal_sha=ev.sha(ref/"resume.pt"),reference_model_exact=model_same,
                reference_adamw_exact=optimizer_same,shard_record_exact_except_elapsed=record_same,
                part=last["part"],updates=last["updates"],feeds=last["feeds"],rows=last["candidates"],
                train_seconds=repeat["train_seconds"],prepare_seconds=repeat["prepare_seconds"])
    ev.write_report(learn.HERE/"resume-replay.json",result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",default="v9-cpu-two23")
    p.add_argument("--first-checkpoint")
    a=p.parse_args()
    check(a.name,a.first_checkpoint)
