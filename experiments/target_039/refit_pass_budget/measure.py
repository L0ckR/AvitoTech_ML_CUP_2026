"""Measure randomized r02 fit size at both matched steps and matched passes."""

import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from assess_refit import official_suffix
from compare import KEYS, checked_scores, digest
from fit_refit import (
    ARM_CUTOFFS, BATCH, EXPANDED, SEEDS, STEPS, label_hash, load_anchor,
    make_plan, prepare_data, run_updates, weights_hash,
)
from kaggle_neural import run_seed_jobs
from neural_prepare import write_json
from neural_train import predictions

CODE = Path(__file__).resolve().parent
PRIOR_SHA = "8196fe48d75732ddf907925ce04c15af8fcd2716d2905d8923affb5e7816fee2"
LONG = (2 * EXPANDED + BATCH - 1) // BATCH


def fit(output, prepared, checkpoint, arm, seed, smoke=False):
    device = "cpu" if smoke else "cuda"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(seed)
    anchor, model = load_anchor(checkpoint, seed)
    model.to(device)
    data = prepare_data(prepared, anchor)
    plan, visits_per_pass, held = make_plan(data.feeds, arm, seed, LONG)
    short_plan, short_passes, _ = make_plan(data.feeds, arm, seed)
    np.testing.assert_array_equal(short_plan, plan[:STEPS * BATCH])
    _, expected, _ = official_suffix(prepared / "val/impressions")
    if smoke:
        held = held[:3]
    output.mkdir(parents=True, exist_ok=False)
    snapshots = {}

    def capture(step):
        if step not in ((1,) if smoke else (STEPS, LONG)):
            return
        path = output / f"scores-{step}.parquet"
        table = predictions(model, data, held, SimpleNamespace(device=device, batch_size=BATCH))
        table = table.with_columns(pl.lit(False).alias("tuning"))
        seal = expected.filter(pl.col("feed_id").is_in(table["feed_id"].unique().implode())) if smoke else expected
        table.write_parquet(path, compression="zstd")
        checked_scores(path, expected=seal, labels=True)
        snapshots[str(step)] = {
            "scores_sha256": digest(path), "weights_sha256": weights_hash(model),
            "label_sha256": label_hash(table),
        }
        model.train()

    audit = run_updates(model, data, plan[:BATCH] if smoke else plan, seed, device, on_step=capture)
    visited = data.feeds[plan[:audit["observed_feeds"]]].select("feed_id", "timestamp")
    visits_file = output / "fit-occurrences.parquet"
    visited.write_parquet(visits_file, compression="zstd")
    if not smoke and set(snapshots) != {str(STEPS), str(LONG)}:
        raise ValueError("Both endpoint predictions must be recorded")
    report = {
        "state": "completed", "smoke": smoke, "arm": arm, "seed": seed,
        "anchor_sha256": digest(checkpoint), "visit_file_sha256": digest(visits_file),
        "short_pass_sizes": short_passes, "long_pass_sizes": visits_per_pass,
        "suffix_sha256": label_hash(expected), "snapshots": snapshots, **audit,
    }
    write_json(output / "run.json", report)
    print(json.dumps(report), flush=True)


def kaggle():
    inputs = Path("/kaggle/input")
    prior_map, = inputs.rglob("prior-map.json")
    campaign, = inputs.rglob("campaign.json")
    original, prepared = campaign.parent, prior_map.parent
    build = json.loads((CODE / "build.json").read_text())
    checks = [
        (campaign, build["campaign_sha256"]),
        (prepared / "preparation.json", build["preparation_sha256"]),
        (prior_map, build["prior_map_sha256"]),
        (prepared / "priors/item_priors.parquet", PRIOR_SHA),
    ]
    for seed in SEEDS:
        checks.append((original / f"seed-{seed}/pretrained.pt", build["anchors"][str(seed)]))
    if not torch.cuda.is_available() or any(digest(path) != sha for path, sha in checks):
        raise ValueError("GPU or exact archived randomized input files are missing")
    _, expected, _ = official_suffix(prepared / "val/impressions")
    if label_hash(expected) != build["suffix_label_sha256"]:
        raise ValueError("Wrong validation suffix")
    out = Path("/kaggle/working")
    devices = list(range(min(2, torch.cuda.device_count())))
    write_json(out / "run-status.json", {"state": "running", "devices": [torch.cuda.get_device_name(i) for i in devices]})

    def worker(task, device, child):
        arm, seed = task
        command = [
            sys.executable, "-u", str(CODE / "measure.py"), "--arm", arm, "--seed", str(seed),
            "--prepared", str(prepared), "--checkpoint", str(original / f"seed-{seed}/pretrained.pt"),
            "--output", str(out / "runs" / arm / f"seed-{seed}"),
        ]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device))
        with (out / f"{arm}-{seed}.log").open("w") as log:
            child(command, env=env, log=log, phase="fixed_pass_budget")

    try:
        run_seed_jobs([(a, s) for s in SEEDS for a in ARM_CUTOFFS], devices, worker)
    except BaseException as error:
        write_json(out / "run-status.json", {"state": "failed", "error": repr(error)})
        raise
    write_json(out / "run-status.json", {"state": "completed", "prior_sha256": PRIOR_SHA})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kaggle", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--arm", choices=tuple(ARM_CUTOFFS))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    for name in ("output", "prepared", "checkpoint"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    if args.kaggle:
        kaggle()
    else:
        fit(args.output, args.prepared, args.checkpoint, args.arm, args.seed, args.smoke)
