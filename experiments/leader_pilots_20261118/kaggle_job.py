"""Kaggle entry point for the matched, sequentially ordered leader pilots."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import torch

from kaggle_neural import audit_training_keys, run_seed_jobs
from neural_prepare import extract_checked, write_json

CODE = Path(__file__).resolve().parent
WORK = Path("/kaggle/working")
SCRATCH = Path("/tmp/avito-leader-raw")


def stage_raw(archive, prepared):
    report = json.loads((prepared / "preparation.json").read_text())
    info = report["splits"]["train"]
    parts = [part for part in info["parts"] if int(part["part"].split("-")[1]) % 8 == 4]
    names = {x["part"] for x in parts}
    prior_map = json.loads((prepared / "prior-map.json").read_text())
    if len(names) != 64 or names.intersection(prior_map["source_parts"]):
        raise ValueError("Pilot requires 64 prespecified out-of-prior-source shards")
    if info["timestamp_max"] >= report["splits"]["val"]["timestamp_min"]:
        raise ValueError("Production training must precede randomized validation")
    records = [x for x in report["files"] if x["path"].startswith("train/item_embeddings/")
               or (x["path"].startswith("train/impressions/") and Path(x["path"]).name in names)]
    if len(records) != 66:
        raise ValueError("Missing raw train data for the pilot")
    with ZipFile(archive) as z:
        for record in records:
            verified = extract_checked(z, record["member"], SCRATCH / record["path"])
            if any(record[k] != verified[k] for k in ("bytes", "crc32")):
                raise ValueError(f"Archive / preparation mismatch in {record['path']}")
    audit = audit_training_keys(prepared, SCRATCH / "train", parts, expected_parts=64)
    if (audit["parts"], audit["feeds"], audit["candidates"]) != (64, 393910, 30867220):
        raise ValueError("Pilot count verification failed")
    return audit


def main():
    archive, = Path("/kaggle/input").rglob("competition.zip")
    prior_map, = Path("/kaggle/input").rglob("prior-map.json")
    main_report, = Path("/kaggle/input").rglob("campaign.json")
    prepared, original = prior_map.parent, main_report.parent
    if json.loads(main_report.read_text())["state"] != "completed" or not torch.cuda.is_available():
        raise RuntimeError("Missing completed r02 or CUDA")
    devices = list(range(min(2, torch.cuda.device_count())))
    info = {"state": "running", "source_campaign_sha256": hashlib.sha256(main_report.read_bytes()).hexdigest(),
            "devices": [torch.cuda.get_device_name(i) for i in devices], "phase": "staging"}
    def save():
        write_json(WORK / "pilot.json", info)
    save()
    try:
        info["audit"] = stage_raw(archive, prepared)
        priors = prepared / "priors/item_priors.parquet"
        def worker(arm, device, child):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), PYTHONPATH=str(CODE))
            production = WORK / "production" / arm
            run = WORK / "runs" / arm
            def stage(module, argv, phase, log):
                child([sys.executable, "-u", str(CODE / module), *map(str, argv)],
                      env=env, log=log, phase=phase)
            with (WORK / f"{arm}.log").open("w") as log:
                stage("continue_train.py", ["--main-root", original, "--prepared", prepared,
                    "--raw", SCRATCH / "train", "--output", production, "--arm", arm], "production", log)
                stage("neural_train.py", ["train", "--raw", prepared / "val", "--features", prepared / "features/val",
                    "--prior-table", priors, "--checkpoint", production / "warm.pt", "--output", run,
                    "--epochs", 8, "--patience", 9, "--schedule-epochs", 20, "--batch-size", 64,
                    "--learning-rate", .0001, "--seed", 666, "--loss", "listnet", "--device", "cuda",
                    "--threads", 2], "randomized_finetune", log)
                stage("neural_train.py", ["predict", "--raw", prepared / "test", "--features", prepared / "features/test",
                    "--prior-table", priors, "--checkpoint", run / "model.pt", "--template", prepared / "sample_submission.parquet",
                    "--output", run / "submission.parquet", "--device", "cuda", "--threads", 2], "test", log)
            trained = json.loads((run / "run.json").read_text())
            print(json.dumps({"arm": arm, "selected_epoch": trained["selected_epoch"], "tune": trained["tuning"],
                              "late": trained["holdout"]}), flush=True)
        for phase, arms in (("tail_with_matched_control", ["control", "tail"]), ("next_event_history", ["history"])):
            info["phase"] = phase
            save()
            run_seed_jobs(arms, devices[:len(arms)], worker)
        production = [json.loads((WORK / "production" / a / "production.json").read_text())
                      for a in ("control", "tail", "history")]
        for key in ("steps", "counts", "initial_rng", "final_rng", "source_checkpoint_sha256"):
            if any(record[key] != production[0][key] for record in production[1:]):
                raise ValueError(f"Unpaired production run: {key}")
        info["phase"] = "scoring"
        save()
        subprocess.run([sys.executable, str(CODE / "assess.py"), "--main", str(original),
            "--runs", str(WORK / "runs"), "--output", str(WORK / "comparison"), "--template",
            str(prepared / "sample_submission.parquet"), "--metadata", str(prepared / "val/impressions")], check=True)
        info.update(state="completed", phase="completed")
        save()
    except BaseException as ex:
        info.update(state="failed", error=repr(ex))
        save()
        raise


if __name__ == "__main__":
    main()
