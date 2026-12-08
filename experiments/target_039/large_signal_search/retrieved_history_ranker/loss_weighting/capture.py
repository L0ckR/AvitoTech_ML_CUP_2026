"""Freeze an exact paired optimizer starting state without touching the active graph training."""
import json
import os
import time
from pathlib import Path

import torch

from .. import evaluate as ev, train
from ..collab_input import continue_graph as graph

START, END = 352, 384
SEEDS = (42, 666)
HERE = Path(__file__).resolve().parent
WORK = train.WORK / "position-weighting"


def capture(start=START, work=WORK, receipt=HERE / "start.json"):
    work.mkdir(parents=True, exist_ok=True)
    proof = {}
    while len(proof) < len(SEEDS):
        for seed in SEEDS:
            if str(seed) in proof:
                continue
            folder = graph.job_for(seed)
            path = work / f"start-{seed}-{start}.pt"
            if not path.exists():
                if json.loads((folder / "progress.json").read_text())["index"] < start:
                    continue
                # resume.pt is published by rename. A hard link binds this name to its exact inode.
                temp = work / f".capture-{os.getpid()}-{seed}.pt"
                os.link(folder / "resume.pt", temp)
                try:
                    check = torch.load(temp, map_location="cpu", weights_only=True)
                    if check["index"] != start:
                        raise RuntimeError(f"Missed the exact starting point for {seed}, now {check['index']}")
                    os.link(temp, path)
                finally:
                    temp.unlink(missing_ok=True)
            state = torch.load(path, map_location="cpu", weights_only=True)
            if (state["index"] != start or state["recipe"]["seed"] != seed or
                    len(state["records"]) != start - state["recipe"]["origin_index"] or
                    not all(opt["state"] for opt in state["opts"])):
                raise ValueError("Invalid graph starting point or missing optimizer moments")
            proof[str(seed)] = dict(index=start, steps=state["steps"], sha256=ev.sha(path))
            print(seed, proof[str(seed)], flush=True)
        if len(proof) != len(SEEDS):
            time.sleep(1)
    ev.write_report(receipt, proof)
    return proof


if __name__ == "__main__":
    torch.set_num_threads(1)
    capture()
