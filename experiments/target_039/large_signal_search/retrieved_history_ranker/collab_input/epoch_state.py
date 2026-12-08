"""Keep the real optimizer states at the first full pass and at the start of cooldown."""
import json
from pathlib import Path

import numpy as np
import torch

from . import continue_graph as graph
from .. import evaluate as ev, train
from ..loss_weighting import capture


def main():
    here = Path(__file__).resolve().parent
    schedule = graph.schedule()
    expected = np.arange(512)
    if not all(np.array_equal(np.sort(row),expected) for row in schedule.reshape(10,512)):
        raise ValueError("Each epoch must visit every source shard exactly once")
    work = train.WORK/"graph-epoch-states"
    count = json.loads((here.parent/"performance_audit"/"epochs.json").read_text())
    updates = count["actual_ours_updates_per_epoch"]
    for step in (512,1024,4096):
        record = capture.capture(step,work,work/f"sources-{step}.json")
        for seed in capture.SEEDS:
            state = torch.load(work/f"start-{seed}-{step}.pt",weights_only=True,map_location="cpu")
            origin = state["recipe"]["origin_index"]
            after = [x["part"] for x in state["records"]]
            if after != schedule[origin:step].tolist() or state["steps"] != updates*(step//512):
                raise ValueError("The captured optimization path differs from the registered schedule")
            if not sum(len(x["state"]) for x in state["opts"]):
                raise ValueError("Missing optimizer state")
        ev.write_report(here/f"full-state-{step}.json",dict(epoch=step//512, updates_per_seed=updates*(step//512),
                        unique_source_shards_per_epoch=512, feeds_per_seed=count["ours_eligible"]*(step//512),
                        candidates_per_seed=count["ours_candidates"]*(step//512),members=record))


if __name__=="__main__":
    torch.set_num_threads(1)
    main()
