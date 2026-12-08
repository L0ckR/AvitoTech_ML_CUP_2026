"""Continue paired checkpoint copies with a changed length allocation of the position loss."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from . import capture
from .. import evaluate as ev, train
from ..collab_input import continue_graph as graph, pair
from ..collab_input.adapter import CollabInput
from ..domain import exploration
from ..gpu_queue import lease
from ..performance_audit import loss_transfer_weights as weights


def factors(shard, probability, eligible, member, rates):
    rng = np.random.default_rng(1579*member.seed + member.index)
    groups = list(train.optimizer_batches(train.batches(shard, eligible, member.args.microbatch, rng, True)))
    result, receipt = weights.shard_factors(shard.size, probability, groups, rates)
    if not np.isfinite(result[eligible]).all() or (result[eligible] < 0).any():
        raise ValueError("Invalid position loss multipliers")
    return result, receipt


def member_at_anchor(seed, device, stack, card):
    folder = capture.WORK / f"branch-{seed}"
    folder.mkdir(exist_ok=True)
    lock = stack.enter_context((folder / "branch.lock").open("a"))
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    file = capture.WORK / f"start-{seed}-{capture.START}.pt"
    startsha = card[str(seed)]["sha256"]
    if ev.sha(file) != startsha:
        raise ValueError("Treatment origin differs from the live checkpoint")
    provenance = dict(start=capture.START, end=capture.END, seed=seed, anchor_sha=startsha,
                      weight_code_sha=ev.sha(Path(weights.__file__)),
                      training_code_sha=ev.sha(Path(train.__file__)),
                      protocol_sha=ev.sha(capture.HERE / "protocol.md"))
    marker = folder / "provenance.json"
    resume = folder / "resume.pt"
    if marker.exists():
        if json.loads(marker.read_text()) != provenance:
            raise ValueError("Treatment specification has changed")
    else:
        if resume.exists():
            raise ValueError("Checkpoint without experiment provenance")
        ev.write_report(marker, provenance)
    if not resume.exists():
        os.link(file, resume)
    member = graph.GraphRun(seed, device, folder)
    if not capture.START <= member.index <= capture.END:
        raise ValueError("Unexpected branch training horizon")
    return member


def run():
    start = capture.HERE / "start.json"
    while not start.exists():
        time.sleep(5)
    card = json.loads(start.read_text())
    with lease("cuda"), ExitStack() as stack:
        torch.set_num_threads(2)
        members = [member_at_anchor(seed, "cuda", stack, card) for seed in capture.SEEDS]
        excluded = pair.excluded_buyers()
        rates = weights.reference_rates(excluded)
        bank = train.get_bank("train", "mmap", "cuda")
        for j in range(min(m.index for m in members), capture.END):
            part = int(members[0].plan[j])
            shard, block, lut = train.prepare("train", part, bank, "cuda")
            covis = CollabInput(block)
            p = exploration(shard)
            eligible = np.flatnonzero(~np.isin(shard.uid, excluded))
            for m in members:
                if m.index > j:
                    continue
                vector, receipt = factors(shard, p, eligible, m, rates)
                norms = []
                row = m.learn(shard, block, lut, covis, p, eligible, position_factors=vector,
                              gradient_norms=norms)
                n = torch.stack(norms).cpu().numpy()
                ev.write_report(m.folder / f"diagnostics-{j+1}.json", dict(
                    preclip_mean=float(n.mean()), preclip_max=float(n.max()),
                    clipped_updates=int((n > 1).sum()), updates=len(n), position=receipt))
                m.persist()
                print("length-weighted", m.seed, row, flush=True)
            del covis, block, lut, shard
        if any(m.index != capture.END for m in members):
            raise ValueError("Incomplete paired continuation")
        ev.write_report(capture.HERE / "finished.json", {
            str(m.seed): dict(steps=m.steps, index=m.index, weights_sha=ev.sha(m.folder/"resume.pt"),
                              provenance_sha=ev.sha(m.folder/"provenance.json")) for m in members})
    # The independent control CPU forecasts use the ordinary endpoints from the same horizon.
    from ..weight_average import forecast
    path = forecast.forecast_path("val", capture.END)
    while not path.with_suffix(".json").exists():
        time.sleep(15)
    subprocess.run([sys.executable, "-u", "-m", __package__ + ".evaluate"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    torch.set_float32_matmul_precision("high")
    run()
