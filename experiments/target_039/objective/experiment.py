"""Train NDCG and expanded-fit rankers with paired randomized-validation controls."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from compare import SEEDS, checked_scores, independent_ensemble
from evaluate import write_submission
from kaggle_neural import run_seed_jobs
from neural_data import FeedData
from neural_model import HistoryRanker
from neural_prepare import write_json
from neural_train import FIT_END, TUNE_END, predictions
from pilot_assess import checked_validation, metrics_for, raw_validation, record

CODE = Path(__file__).resolve().parent
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
STAGES = ("control", "ndcg", "expanded")
CAMPAIGN_SHA256 = "5627de9da70aac5aa02e92738e56f2430f6eef34365ee72d3073c42e7e7a4f4b"


def saved_json(path):
    return json.loads(path.read_text())


def train_worker(task, device, child, original, prepared):
    arm, seed = task
    folder = WORK / "runs" / arm / f"seed-{seed}"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), PYTHONPATH=str(CODE))
    warm = original / f"seed-{seed}/pretrained.pt"
    prior = prepared / "priors/item_priors.parquet"
    fit = [sys.executable, "-u", CODE / "neural_train.py", "train", "--raw", prepared / "val",
           "--features", prepared / "features/val", "--prior-table", prior,
           "--checkpoint", warm, "--output", folder, "--epochs", 12, "--schedule-epochs", 20,
           "--patience", 6, "--batch-size", 64, "--learning-rate", .0001, "--seed", seed,
           "--device", "cuda", "--threads", 2, "--loss", "ndcg" if arm == "ndcg" else "listnet"]
    expanded = arm == "expanded"
    if expanded:
        control = saved_json(WORK / "runs/control" / f"seed-{seed}/run.json")
        selected = control["selected_epoch"]
        fit[fit.index("--epochs") + 1] = selected
        fit += ["--refit", "--refit-until", TUNE_END]
    with (WORK / f"{arm}-{seed}.log").open("w") as log:
        if expanded and selected == 0:
            folder.mkdir(parents=True)
            (folder / "model.pt").write_bytes(warm.read_bytes())
            write_json(folder / "run.json", {"state": "completed", "selected_epoch": 0})
        else:
            child(list(map(str, fit)), env=env, log=log, phase="fitting")
        if expanded:
            score = [sys.executable, "-u", CODE / "experiment.py", "expanded-validation",
                     "--prepared", prepared, "--folder", folder]
            child(list(map(str, score)), env=env, log=log, phase="late_validation")


def expanded_validation(prepared, folder):
    torch.set_num_threads(2)
    checkpoint = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    model = HistoryRanker(**checkpoint["model_params"]).cuda()
    model.load_state_dict(checkpoint["state_dict"])
    data = FeedData(
        prepared / "val", history_limit=checkpoint["model_params"]["history_limit"],
        features=prepared / "features/val", feature_names=checkpoint["feature_names"],
        prior_table=prepared / "priors/item_priors.parquet",
    )
    data.set_normalization(checkpoint["normalization"])
    times = data.feeds["timestamp"].to_numpy()
    fit, extra, late = (
        times <= FIT_END, (times > FIT_END) & (times <= TUNE_END), times > TUNE_END
    )
    if (fit.sum(), extra.sum(), late.sum()) != (7543, 2069, 4811):
        raise ValueError("Unexpected randomized chronology")
    options = SimpleNamespace(batch_size=64, device="cuda")
    values = predictions(model, data, np.flatnonzero(late), options)
    values.with_columns(pl.lit(False).alias("tuning")).write_parquet(folder / "validation_predictions.parquet")


def assess(original, prepared):
    expected, metadata = raw_validation(prepared / "val/impressions")
    old = checked_validation(original / "ensemble-validation.parquet", expected)["score"].to_numpy()
    values = metadata.with_columns(pl.Series("r02", metrics_for(metadata, expected, old)))
    report = {"ensembles": {}, "runs": {}}
    for arm in STAGES:
        late_only = arm == "expanded"
        rows = expected.filter(~pl.col("tuning")) if late_only else expected
        groups = metadata.filter(~pl.col("tuning")) if late_only else metadata
        frames = []
        for seed in SEEDS:
            folder = WORK / "runs" / arm / f"seed-{seed}"
            run = saved_json(folder / "run.json")
            if run["state"] != "completed":
                raise ValueError(f"Incomplete training {arm} seed {seed}")
            if late_only and run["selected_epoch"] and run["protocol"]["fit_feeds"] != 9612:
                raise ValueError("Expanded fit has the wrong number of feeds")
            report["runs"][f"{arm}/{seed}"] = run["selected_epoch"]
            frames.append(checked_validation(folder / "validation_predictions.parquet", rows))
        stats = metrics_for(groups, rows, independent_ensemble(frames))
        if late_only:
            scores = groups.select("feed_id").with_columns(pl.Series(arm, stats))
            values = values.join(scores, on="feed_id", how="left", validate="1:1")
        else:
            values = values.with_columns(pl.Series(arm, stats))
        report["ensembles"][arm] = {}
        for split, flag in (("tuning", True), ("late", False)):
            if late_only and flag:
                continue
            part = values.filter(pl.col("tuning") == flag)
            report["ensembles"][arm][split] = {
                "vs_r02": record(part, "r02", arm),
                "vs_control": record(part, "control", arm),
            }
    selected = max(("ndcg", "expanded"),
                   key=lambda key: report["ensembles"][key]["late"]["vs_r02"]["delta_ndcg"])
    if report["ensembles"][selected]["late"]["vs_r02"]["delta_ndcg"] <= 0:
        selected = None
    report.update(selected=selected, state="validation_complete")
    values.write_parquet(WORK / "objective-per-feed.parquet")
    write_json(WORK / "objective-report.json", report)
    print(json.dumps(report), flush=True)
    return report


def predict_selected(arm, prepared, devices):
    template = prepared / "sample_submission.parquet"

    def worker(seed, device, child):
        folder = WORK / "runs" / arm / f"seed-{seed}"
        args = [sys.executable, "-u", CODE / "neural_train.py", "predict", "--raw", prepared / "test",
                "--features", prepared / "features/test", "--prior-table", prepared / "priors/item_priors.parquet",
                "--checkpoint", folder / "model.pt", "--output", folder / "submission.parquet",
                "--template", template, "--device", "cuda", "--threads", 2]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), PYTHONPATH=str(CODE))
        with (WORK / f"predict-{arm}-{seed}.log").open("w") as log:
            child(list(map(str, args)), env=env, log=log, phase="test")

    run_seed_jobs(SEEDS, devices, worker)
    keys = pl.read_parquet(template, columns=["feed_id", "item_id"])
    keys = keys.with_columns(pl.all().cast(pl.Int64)).sort("feed_id", "item_id")
    sources = [checked_scores(WORK / "runs" / arm / f"seed-{seed}/submission.parquet", keys) for seed in SEEDS]
    output = WORK / f"submission-objective-{arm}.parquet"
    write_submission(keys.with_columns(pl.Series("score", independent_ensemble(sources))), template, output)
    return {"file": output.name, "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("run", "expanded-validation"), default="run")
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    if args.mode == "expanded-validation":
        expanded_validation(args.prepared, args.folder)
        return
    campaign, = INPUT.rglob("campaign.json")
    priors, = INPUT.rglob("prior-map.json")
    if hashlib.sha256(campaign.read_bytes()).hexdigest() != CAMPAIGN_SHA256:
        raise ValueError("Expected archived r02 campaign")
    original, prepared = campaign.parent, priors.parent
    devices = list(range(min(2, torch.cuda.device_count())))
    if not devices:
        raise RuntimeError("This experiment requires a Kaggle GPU")
    print(json.dumps({"devices": [torch.cuda.get_device_name(n) for n in devices]}), flush=True)

    def worker(task, device, child):
        return train_worker(task, device, child, original, prepared)

    tasks = [(arm, seed) for seed in SEEDS for arm in ("control", "ndcg")]
    run_seed_jobs(tasks, devices, worker)
    run_seed_jobs([("expanded", seed) for seed in SEEDS], devices, worker)
    report = assess(original, prepared)
    if report["selected"] is not None:
        report["submission"] = predict_selected(report["selected"], prepared, devices)
    report["state"] = "completed"
    write_json(WORK / "objective-report.json", report)


if __name__ == "__main__":
    main()
