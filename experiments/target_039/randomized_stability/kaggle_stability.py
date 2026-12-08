"""Audit recovered production checkpoints and run their fixed randomized continuations."""

import json
import os
import sys
from pathlib import Path

import torch

from assess_stability import assess
from compare import digest
from kaggle_neural import run_seed_jobs
from neural_prepare import write_json
from resume import DATA_MANIFEST, SEED, audited_inputs
from train_stability import EPOCHS, NAMES, PARENTS

CODE = Path(__file__).resolve().parent
WORK = Path("/kaggle/working")


def main():
    inputs = Path("/kaggle/input")
    prior_map, = inputs.rglob("prior-map.json")
    campaign, = inputs.rglob("campaign.json")
    checkpoint_manifest, = inputs.rglob(DATA_MANIFEST)
    prepared, original = prior_map.parent, campaign.parent
    build = json.loads((CODE / "build.json").read_text())
    if (
        not torch.cuda.is_available() or json.loads(campaign.read_text())["state"] != "completed"
        or digest(campaign) != build["r02_campaign_sha256"]
        or digest(prepared / "preparation.json") != build["preparation_sha256"]
        or digest(prior_map) != build["prior_map_sha256"]
    ):
        raise RuntimeError("Need the pinned r02 archive and CUDA")
    devices = list(range(min(2, torch.cuda.device_count())))
    journal = {"state": "running", "phase": "checkpoint_audit", "build": build,
               "devices": [torch.cuda.get_device_name(i) for i in devices]}

    def save(**fields):
        journal.update(fields)
        write_json(WORK / "randomized-stability.json", journal)

    save()
    try:
        torch.set_num_threads(2)
        manifest, files = audited_inputs(checkpoint_manifest, build, original / f"seed-{SEED}/pretrained.pt")
        save(phase="randomized_adaptation", checkpoint_inputs=manifest)

        def worker(name, device, run):
            parent, mode = name.split("-")
            checkpoint, _ = files[parent]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), PYTHONPATH=str(CODE))
            with (WORK / f"{name}.log").open("w") as log:
                run([
                    sys.executable, "-u", str(CODE / "train_stability.py"), "--mode", mode, "--parent", parent,
                    "--checkpoint", str(checkpoint), "--original", str(original), "--prepared", str(prepared),
                    "--output", str(WORK / "runs" / name),
                ], env=env, log=log, phase="randomized_adaptation")

        run_seed_jobs(NAMES, devices, worker)
        records = {name: json.loads((WORK / "runs" / name / "run.json").read_text()) for name in NAMES}
        for name, run in records.items():
            if (
                run["state"] != "completed" or len(run["epochs"]) != EPOCHS
                or run["checkpoint_sha256"] != manifest["arms"][run["parent"]]["checkpoint_sha256"]
                or (run["fit_feeds"], run["fit_steps_per_epoch"]) != (7543, 236)
            ):
                raise ValueError(f"Incorrect fixed randomized schedule for {name}")
        for field in ("randomized_order_sha256", "randomized_rng_start", "randomized_rng_end"):
            if len({run[field] for run in records.values()}) != 1:
                raise ValueError(f"Randomized budget parity failed: {field}")
        for parent in PARENTS:
            full, frozen = (records[f"{parent}-{mode}"] for mode in ("full", "head"))
            if (
                full["backbone_sha256_before"] != frozen["backbone_sha256_before"]
                or full["heads_sha256_before"] != frozen["heads_sha256_before"]
            ):
                raise ValueError(f"Pre-adaptation weights differ for {parent}")
        save(phase="assessment")
        assess(original, prepared, WORK / "runs", WORK / "comparison")
        save(state="completed", phase="completed")
    except BaseException as error:
        save(state="failed", error=repr(error))
        raise


if __name__ == "__main__":
    main()
