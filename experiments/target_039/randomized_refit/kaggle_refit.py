"""Run two independent matched r02 seeds using only randomized fit and validation."""

import json
import os
import sys
from pathlib import Path

import torch

from assess_refit import assess, official_suffix
from compare import digest
from fit_refit import ARM_CUTOFFS, SEEDS, label_hash
from kaggle_neural import run_seed_jobs
from neural_prepare import write_json

CODE = Path(__file__).resolve().parent
WORK = Path("/kaggle/working")


def main():
    inputs = Path("/kaggle/input")
    prior_map, = inputs.rglob("prior-map.json")
    campaign, = inputs.rglob("campaign.json")
    original, prepared = campaign.parent, prior_map.parent
    build = json.loads((CODE / "build.json").read_text())
    val = prepared / "val/impressions"
    sidecar = CODE / "sid-policy.parquet"
    if (
        not torch.cuda.is_available() or json.loads(campaign.read_text())["state"] != "completed"
        or digest(campaign) != build["campaign_sha256"]
        or digest(prepared / "preparation.json") != build["preparation_sha256"]
        or digest(prior_map) != build["prior_map_sha256"] or digest(sidecar) != build["sid_policy_sha256"]
    ):
        raise RuntimeError("Expected the pinned original r02, prepared randomness and SID validation data")
    devices = list(range(min(2, torch.cuda.device_count())))
    journal = {"state": "running", "phase": "input_audit", "build": build,
               "devices": [torch.cuda.get_device_name(i) for i in devices]}

    def save(**details):
        journal.update(details)
        write_json(WORK / "randomized-refit.json", journal)

    save()
    try:
        for seed in SEEDS:
            anchor = original / f"seed-{seed}/pretrained.pt"
            if digest(anchor) != build["anchors"][str(seed)]:
                raise ValueError(f"Wrong original P checkpoint for seed {seed}")
        _, expected, meta = official_suffix(val)
        seal = label_hash(expected)
        if seal != build["suffix_label_sha256"]:
            raise ValueError("Official validation labels differ from frozen suffix")
        save(phase="matched_training", suffix_feeds=len(meta), suffix_candidates=len(expected), suffix_label_sha256=seal)

        def worker(task, device, child):
            arm, seed = task
            outfile = WORK / "runs" / arm / f"seed-{seed}"
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), PYTHONPATH=str(CODE))
            argv = [
                sys.executable, "-u", str(CODE / "fit_refit.py"), "--arm", arm, "--seed", str(seed),
                "--prepared", str(prepared), "--checkpoint", str(original / f"seed-{seed}/pretrained.pt"),
                "--output", str(outfile),
            ]
            with (WORK / f"{arm}-{seed}.log").open("w") as log:
                child(argv, env=env, log=log, phase="fixed_randomized_fit_and_suffix")
        tasks = [(arm, seed) for seed in SEEDS for arm in ARM_CUTOFFS]
        run_seed_jobs(tasks, devices, worker)
        save(phase="suffix_assessment")
        assess(original, val, WORK / "runs", WORK / "comparison", sidecar, build)
        save(state="completed", phase="completed")
    except BaseException as error:
        save(state="failed", error=repr(error))
        raise


if __name__ == "__main__":
    main()
