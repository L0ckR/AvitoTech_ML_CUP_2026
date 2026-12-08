"""Continue the matched 28- and 34-input student experiments through their planned learning-rate cooldown."""
import argparse
import json
import shutil

import torch

from ..dec04_readout.ridge import digest
from ..dec05_e125_packed.train import store


def initialize(area):
    src = area/"exam-replica"
    area = area/"five-epochs"
    dst = area/"exam-replica"
    dst.mkdir(parents=True,exist_ok=True)
    file = src/"epoch-state.pt"
    meta = json.loads((src/"source.json").read_text())
    state = torch.load(file, map_location="cpu", mmap=True, weights_only=True)
    rec = state["record"]
    if rec["epochs"] != 2 or rec["schedule_epochs"] != 5 or rec["source_seed"] != 17321 or len(rec["columns"]) not in (28,34):
        raise ValueError("Unexpected two-epoch source experiment")
    if state["epoch"] != 2 or state["step"] != 11126 or rec["selected_fidx_sha256"] != meta["selected_fidx_sha256"]:
        raise ValueError("Missing complete prefix of the fixed training schedule")
    prefix = {"weights":[digest(src/f"epoch-{k}.pt") for k in (1,2)], "full_optimizer_rng":digest(file),
              "resume_step":state["step"],"previous_target":2,"new_target":5,"schedule_epochs":5,"record":rec}
    path=area/"continuation.json"
    if path.exists() and json.loads(path.read_text()) != prefix:
        raise ValueError("Source continuation no longer matches the original student")
    path.write_text(json.dumps(prefix,indent=2)+"\n")
    for k in (1,2):
        history=src/f"epoch-{k}.pt"
        target=dst/history.name
        if not target.is_file():
            pending=target.with_suffix(".pending")
            shutil.copyfile(history,pending)
            pending.replace(target)
        if digest(target)!=prefix["weights"][k-1]:
            raise ValueError("Source prefix snapshot mismatch")
    if not (dst/file.name).exists():
        state["record"] = {**rec,"epochs":5}
        store(dst/file.name,state)
    return area


if __name__=="__main__":
    from .replica import train
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory",action="store_true")
    args=parser.parse_args()
    train(args.trajectory,five=True)
