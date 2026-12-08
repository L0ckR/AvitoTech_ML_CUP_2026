"""Launch the fixed three-seed continuation from exactly pinned Kaggle inputs."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from compare import SEEDS, checked_scores, digest
from neural_prepare import write_json
from refit_full import CODE, SID_FEEDS, export, test_keys


def mount_artifact(inputs, reference, relative):
    owner, notebook, _ = reference.split("/")
    paths = [
        inputs / "notebooks" / owner / notebook / relative,
        inputs / notebook / relative,
    ]
    existing = [path for path in paths if path.is_file()]
    if len(existing) != 1:
        raise ValueError(f"Expected one mount for {reference}/{relative}, found {existing}")
    return existing[0]


def sid_gate_digest(keys, scores):
    sizes = keys.group_by("feed_id").len().sort("feed_id")["len"].to_numpy()
    selected = (51 <= sizes) & (sizes <= 119)
    if selected.sum() != SID_FEEDS:
        raise ValueError("Unexpected coverage of the public SID feed gate")
    active = np.repeat(selected, sizes)
    keyed = keys.to_numpy()[active].astype("<i8", copy=False)
    bits = np.asarray(scores, dtype="<f4")[active].view("<u4").astype("<i8")
    return hashlib.sha256(np.column_stack((keyed, bits)).tobytes()).hexdigest(), int(active.sum())


def preflight(inputs, build):
    refs = build["kernel_inputs"]
    preparation = mount_artifact(inputs, refs["prepared"], "prepared/preparation.json")
    campaign = mount_artifact(inputs, refs["anchors"], "campaign.json")
    sid = mount_artifact(inputs, refs["sid"], refs["sid_artifact"])
    prepared, original = preparation.parent, campaign.parent
    template = prepared / "sample_submission.parquet"
    for path, expected in (
        (preparation, build["preparation_sha256"]), (campaign, build["anchor_campaign_sha256"]),
        (sid, build["sid_sha256"]), (template, build["template_sha256"]),
        *((original / f"seed-{seed}/pretrained.pt", build["anchors"][str(seed)]) for seed in SEEDS),
    ):
        if digest(path) != expected:
            raise ValueError(f"Pinned mount artifact hash differs from {path}")
    keys = test_keys(template)
    sha, rows = sid_gate_digest(keys, checked_scores(sid, keys)["score"].to_numpy())
    if sha != build["published_sid_gate_sha256"] or rows != build["published_sid_gate_rows"]:
        raise ValueError("Mounted source must match all selected public SID scores by exact candidate key")
    (CODE / build["sid_file"]).symlink_to(sid.resolve())
    return prepared, original, template


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--working", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--audit-only", action="store_true", help="Check mounts and run the historical export fixture")
    args = parser.parse_args()
    args.working.mkdir(parents=True, exist_ok=True)
    build = json.loads((CODE / "build.json").read_text())
    journal = {"state": "running", "phase": "pinned_input_audit", "build_sha256": digest(CODE / "build.json")}
    journal_path = args.working / "full-randomized-refit.json"

    def save(**changes):
        journal.update(changes)
        write_json(journal_path, journal)

    save()
    try:
        prepared, original, template = preflight(args.inputs, build)
        if args.audit_only:
            fixture = export(args.working / "fixture", template, original, build, fixture=True)
            save(state="verified_fixture", phase="completed", export_fixture=fixture)
            return
        if digest(prepared / "priors/item_priors.parquet") != build["prior_sha256"]:
            raise ValueError("Canonical prior table must be mounted for the new training")
        devices = list(range(min(2, torch.cuda.device_count())))
        if not devices:
            raise RuntimeError("The prescribed complete refit requires an enabled GPU accelerator")
        from kaggle_neural import run_seed_jobs
        save(phase="fixed_472_step_training", devices=[torch.cuda.get_device_name(i) for i in devices])
        runs = args.working / "runs"

        def worker(seed, device, child):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device))
            command = [
                sys.executable, "-u", str(CODE / "refit_full.py"), "fit", "--original", str(original),
                "--prepared", str(prepared), "--runs", str(runs), "--seed", str(seed),
                "--device", "cuda", "--threads", "2",
            ]
            with (args.working / f"seed-{seed}.log").open("w") as log:
                child(command, env=env, log=log, phase="full_randomized_fit_and_test_inference")

        run_seed_jobs(SEEDS, devices, worker)
        save(phase="single_fixed_candidate_export")
        result = export(args.working / "export", template, runs, build)
        save(state="completed", phase="completed", export=result)
    except BaseException as error:
        save(state="failed", error=repr(error))
        raise


if __name__ == "__main__":
    main()
