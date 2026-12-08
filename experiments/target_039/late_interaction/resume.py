"""Resume randomized late-interaction ranks from the audited epoch-zero checkpoints."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

from assess_interaction import ARMS, assess
from compare import digest
from kaggle_neural import run_seed_jobs
from model import from_checkpoint
from neural_prepare import write_json
from train_interaction import EVENTS, SEED, SOURCE_COUNTS, STEPS, fit_randomized

CODE = Path(__file__).resolve().parent
WORK = Path("/kaggle/working")
DATA_MANIFEST = "late-interaction-checkpoints.json"
SOURCE_KERNEL = "locker222/avito-039-late-interaction-20261118"
SOURCE_SHA = "2d232ad94f9217364f23f8bc712195b9cd39a9ea21bc2d68dfc7096d24205697"
PAIRED_FIELDS = ("feeds", "steps", "amp_skipped", "feed_order_sha256", "checkpoint_sha256", "rng_start", "rng_end")


def load_checkpoint(path, original):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    fields = ("model_params", "feature_names", "normalization")
    if (
        saved.get("epoch") != 0 or saved.get("late_interaction") != 1
        or saved.get("late_interaction_history") != EVENTS
        or any(saved[name] != original[name] for name in fields)
        or not all(torch.isfinite(tensor).all() for tensor in saved["state_dict"].values())
    ):
        raise ValueError(f"Invalid post-production epoch-zero checkpoint: {path.name}")
    return saved, from_checkpoint(saved, seed=SEED, event_limit=EVENTS)


def audited_inputs(path, config, anchor_path):
    if digest(path) != config["resume_manifest_sha256"] or digest(anchor_path) != config["anchor_sha256"]:
        raise ValueError("Resume manifest or archived r02 anchor SHA-256 differs")
    manifest = json.loads(path.read_text())
    if (
        manifest.get("schema") != 1 or manifest.get("source_kernel") != SOURCE_KERNEL
        or manifest.get("source_kernel_version") != 1 or manifest.get("script_sha256") != SOURCE_SHA
        or manifest.get("anchor_sha256") != config["anchor_sha256"] or set(manifest.get("arms", {})) != set(ARMS)
    ):
        raise ValueError("Unexpected resume checkpoint manifest")
    anchor = torch.load(anchor_path, weights_only=True, map_location="cpu")
    reports, files = {}, {}
    for arm in ARMS:
        entry = manifest["arms"][arm]
        checkpoint, production = path.parent / f"{arm}-model.pt", path.parent / f"{arm}-production.json"
        for key, expected in (("checkpoint", checkpoint), ("production", production)):
            if entry[f"{key}_file"] != expected.name or digest(expected) != entry[f"{key}_sha256"]:
                raise ValueError(f"Unexpected {arm} {key} path or SHA-256")
        record = json.loads(production.read_text())
        bias = record.get("position_bias", [])
        if (
            record["feeds"] != SOURCE_COUNTS["feeds"] or record["steps"] != STEPS["production"]
            or record["checkpoint_sha256"] != config["anchor_sha256"]
            or len(bias) != 9 or not np.isfinite(bias).all() or not np.isfinite(record["loss"])
            or not (0 <= record["amp_skipped"] < record["steps"])
        ):
            raise ValueError(f"{arm} production pass is missing its matched supervision")
        load_checkpoint(checkpoint, anchor)
        files[arm], reports[arm] = (checkpoint, production), record
    for field in PAIRED_FIELDS:
        if len({reports[arm][field] for arm in ARMS}) != 1:
            raise ValueError(f"Production checkpoints are from unmatched trajectories: {field}")
    if len({digest(files[arm][0]) for arm in ARMS}) != len(ARMS):
        raise ValueError("Distinct objective arms contain identical checkpoints")
    return manifest, files


def worker(args):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    anchor_path = args.original / f"seed-{SEED}/pretrained.pt"
    anchor = torch.load(anchor_path, map_location="cpu", weights_only=True)
    checkpoint, model = load_checkpoint(args.checkpoint, anchor)
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.production, args.output / "production.json")
    production = json.loads(args.production.read_text())
    resume = {
        "source_kernel": SOURCE_KERNEL, "source_kernel_version": 1,
        "source_script_sha256": SOURCE_SHA, "checkpoint_sha256": digest(args.checkpoint),
        "production_sha256": digest(args.production),
    }
    fit_randomized(args, checkpoint, model.cuda(), production, "cuda", resume)


def main():
    inputs = Path("/kaggle/input")
    prior_map, = inputs.rglob("prior-map.json")
    campaign, = inputs.rglob("campaign.json")
    sid_submission, = inputs.rglob("submission-sid-next-r02.parquet")
    resume_manifest, = inputs.rglob(DATA_MANIFEST)
    prepared, original = prior_map.parent, campaign.parent
    build = json.loads((CODE / "build.json").read_text())
    sid_policy = CODE / "sid-policy.parquet"
    if (
        not torch.cuda.is_available()
        or json.loads(campaign.read_text())["state"] != "completed"
        or digest(campaign) != build["r02_campaign_sha256"]
        or digest(sid_policy) != build["sid_policy_sha256"]
        or digest(sid_submission) != build["sid_test_sha256"]
    ):
        raise RuntimeError("Need the pinned original r02, SID references and CUDA")
    devices = list(range(min(len(ARMS), torch.cuda.device_count())))
    journal = {
        "state": "running", "phase": "checkpoint_audit", "build": build,
        "devices": [torch.cuda.get_device_name(i) for i in devices],
    }

    def save(**fields):
        journal.update(fields)
        write_json(WORK / "late-interaction-resume.json", journal)

    save()
    try:
        torch.set_num_threads(2)
        manifest, files = audited_inputs(resume_manifest, build, original / f"seed-{SEED}/pretrained.pt")
        save(phase="randomized_finetuning", checkpoint_inputs=manifest)

        def launch(arm, device, run):
            checkpoint, production = files[arm]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), PYTHONPATH=str(CODE))
            with (WORK / f"{arm}.log").open("w") as log:
                run([
                    sys.executable, "-u", str(CODE / "resume.py"), "--arm", arm,
                    "--checkpoint", str(checkpoint), "--production", str(production),
                    "--original", str(original), "--prepared", str(prepared),
                    "--output", str(WORK / "runs" / arm),
                ], env=env, log=log, phase="randomized_finetuning")

        run_seed_jobs(ARMS, devices, launch)
        results = [json.loads((WORK / "runs" / arm / "run.json").read_text()) for arm in ARMS]
        for result, arm in zip(results, ARMS):
            if result["state"] != "completed" or result["resume"]["checkpoint_sha256"] != manifest["arms"][arm]["checkpoint_sha256"]:
                raise ValueError(f"Wrong resume seed checkpoint for {arm}")
        for field in ("fit_counts", "randomized_order_sha256", "randomized_rng_start", "randomized_rng_end"):
            if results[0][field] != results[1][field]:
                raise ValueError(f"Unpaired randomized training: {field}")
        save(phase="assessment")
        assess(original, WORK / "runs", WORK / "comparison", prepared, sid_policy, sid_submission)
        save(state="completed", phase="completed")
    except BaseException as error:
        save(state="failed", error=repr(error))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS)
    for key in ("original", "prepared", "checkpoint", "production", "output"):
        parser.add_argument(f"--{key}", type=Path)
    args = parser.parse_args()
    if args.arm is None:
        main()
    else:
        worker(args)
