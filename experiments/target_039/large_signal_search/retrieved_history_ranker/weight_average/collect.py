"""Capture immutable source weights at the boundaries of complete train shards."""
import json
import time
from pathlib import Path

import torch

from .. import train
from ..collab_input import continue_graph as graph

HERE = Path(__file__).resolve().parent
WORK = train.WORK / "weight-average"
SEEDS = (42, 666)
WINDOWS = ((169, 200), (225, 256))


def folder(seed):
    return WORK / f"seed-{seed}"


def frame(seed, index):
    return folder(seed) / f"{index:04d}.pt"


def collect():
    torch.set_num_threads(1)
    remaining = {}
    for seed in SEEDS:
        folder(seed).mkdir(parents=True, exist_ok=True)
        remaining[seed] = [idx for first, last in WINDOWS for idx in range(first, last + 1)
                           if not frame(seed, idx).exists()]
    while any(remaining.values()):
        for seed, needed in remaining.items():
            if not needed:
                continue
            slot = needed[0]
            progress = json.loads((graph.job_for(seed) / "progress.json").read_text())["index"]
            if progress < slot:
                continue
            source = graph.job_for(seed) / "resume.pt"
            # The trainer replaces this file atomically. Reading one file handle
            # binds metadata and model parameters to the same update.
            with source.open("rb") as handle:
                state = torch.load(handle, map_location="cpu", weights_only=True)
            if state["index"] != slot or state["recipe"]["seed"] != seed:
                raise RuntimeError(f"Missed the requested immutable snapshot {seed}/{slot}, current {state['index']}")
            last = state["records"][-1]
            if last["index"] != slot or state["steps"] != last["steps"]:
                raise ValueError("Invalid training record")
            captured = {key: state[key] for key in ("index", "steps", "recipe", "model")}
            captured["last"] = last
            graph.save(frame(seed, slot), captured)
            needed.pop(0)
            if slot in {edge for window in WINDOWS for edge in window}:
                print(f"captured {seed}/{slot} at optimizer step {state['steps']}", flush=True)
        if any(remaining.values()):
            time.sleep(1.5)


if __name__ == "__main__":
    collect()
