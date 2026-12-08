"""Stage and evaluate one matched Kaggle comparison of supervision order."""

import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from assess_joint import ARMS, assess
from compare import digest
from kaggle_neural import run_seed_jobs
from leader_stage import SCRATCH, stage_raw
from neural_prepare import write_json
from train_joint import BATCH

CODE = Path(__file__).resolve().parent
WORK = Path("/kaggle/working")


def main():
    inputs = Path("/kaggle/input")
    (archive,) = inputs.rglob("competition.zip")
    (prior_map,) = inputs.rglob("prior-map.json")
    (campaign,) = inputs.rglob("campaign.json")
    prepared, original = prior_map.parent, campaign.parent
    if (
        json.loads(campaign.read_text())["state"] != "completed"
        or not torch.cuda.is_available()
    ):
        raise RuntimeError("Need completed r02 and CUDA")
    sid_policy = CODE / "sid-policy.parquet"
    build = json.loads((CODE / "build.json").read_text())
    if digest(sid_policy) != build["sid_policy_sha256"]:
        raise ValueError("Cached SID reference differs from the build")
    devices = list(range(min(2, torch.cuda.device_count())))
    info = {
        "state": "running",
        "phase": "staging",
        "r02_campaign_sha256": digest(campaign),
        "devices": [torch.cuda.get_device_name(index) for index in devices],
    }

    def save():
        write_json(WORK / "joint-pilot.json", info)

    save()
    try:
        info["audit"] = stage_raw(archive, prepared)
        info["phase"] = "paired_training"
        save()

        def worker(arm, device, child):
            env = dict(
                os.environ, CUDA_VISIBLE_DEVICES=str(device), PYTHONPATH=str(CODE)
            )
            run = WORK / "runs" / arm
            with (WORK / f"{arm}.log").open("w") as log:

                def launch(module, arguments, phase):
                    child(
                        [
                            sys.executable,
                            "-u",
                            str(CODE / module),
                            *map(str, arguments),
                        ],
                        env=env,
                        log=log,
                        phase=phase,
                    )

                launch(
                    "train_joint.py",
                    [
                        "--anchor",
                        original,
                        "--prepared",
                        prepared,
                        "--raw",
                        SCRATCH / "train",
                        "--output",
                        run,
                        "--arm",
                        arm,
                    ],
                    "training",
                )
                launch(
                    "neural_train.py",
                    [
                        "predict",
                        "--raw",
                        prepared / "test",
                        "--features",
                        prepared / "features/test",
                        "--prior-table",
                        prepared / "priors/item_priors.parquet",
                        "--checkpoint",
                        run / "model.pt",
                        "--template",
                        prepared / "sample_submission.parquet",
                        "--output",
                        run / "submission.parquet",
                        "--device",
                        "cuda",
                        "--threads",
                        2,
                        "--batch-size",
                        BATCH,
                    ],
                    "test_scores",
                )
            return json.loads((run / "run.json").read_text())

        sequential, interleaved = run_seed_jobs(ARMS, devices, worker)
        for key in (
            "production_counts",
            "production_feed_order_sha256",
            "randomized_feed_order_sha256",
            "anchor_sha256",
            "split_counts",
        ):
            if sequential[key] != interleaved[key]:
                raise ValueError(f"Branches differ at fixed {key}")
        for key in ("updates", "feeds", "initial_dropout_rng", "final_dropout_rng"):
            if sequential["schedule"][key] != interleaved["schedule"][key]:
                raise ValueError(f"Branches do not match their {key}")
        info["phase"] = "scoring"
        info["removed_amp_updates"] = {
            arm: record["schedule"]["skipped_updates"]
            for arm, record in zip(ARMS, (sequential, interleaved))
        }
        save()
        assess(
            original,
            WORK / "runs",
            WORK / "comparison",
            prepared / "sample_submission.parquet",
            prepared / "val/impressions",
            sid_policy,
        )
        info.update(state="completed", phase="completed")
        save()
    except BaseException as exc:
        info.update(state="failed", error=repr(exc))
        save()
        raise


if __name__ == "__main__":
    main()
