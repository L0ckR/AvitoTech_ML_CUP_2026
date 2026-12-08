"""Stage official data, make frozen feed weights, and run the paired density pilot."""

import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import lightgbm as lgb
import numpy as np
import polars as pl
import torch

from assess_density import ARMS
from compare import digest
from domain_overlap import normalized_weight, origin_probability, summarize
from fit_density import pilot_shard
from kaggle_neural import audit_training_keys, run_seed_jobs
from neural_prepare import extract_checked, write_json

CODE = Path(__file__).resolve().parent
WORK = Path("/kaggle/working")
SCRATCH = Path("/tmp/avito-density-data")
RAW_TRAIN = SCRATCH / "train"


def stage_production(archive, prepared, fitting):
    preparation = json.loads((prepared / "preparation.json").read_text())
    train = preparation["splits"]["train"]
    if train["timestamp_max"] >= preparation["splits"]["val"]["timestamp_min"]:
        raise ValueError("Production training must precede randomized impressions")
    picked = [entry for entry in train["parts"] if pilot_shard(entry["part"])]
    names = {entry["part"] for entry in picked}
    priors = json.loads((prepared / "prior-map.json").read_text())
    excluded = (
        set(priors["source_parts"])
        | set(fitting["production_fit_shards"])
        | set(fitting["production_check_shards"])
    )
    if len(names) != 128 or names & excluded:
        raise ValueError(
            "Pilot needs 128 predetermined shards disjoint from prior and density sources"
        )
    records = [
        record
        for record in preparation["files"]
        if record["path"].startswith("train/item_embeddings/")
        or (
            record["path"].startswith("train/impressions/")
            and Path(record["path"]).name in names
        )
    ]
    if len(records) != 130:
        raise ValueError("Missing archive index entries")
    with ZipFile(archive) as source:
        for record in records:
            checked = extract_checked(
                source, record["member"], SCRATCH / record["path"]
            )
            if any(checked[name] != record[name] for name in ("bytes", "crc32")):
                raise ValueError(
                    f"Archive differs from prepared inputs for {record['path']}"
                )
    audit = audit_training_keys(prepared, RAW_TRAIN, picked, expected_parts=128)
    if (audit["feeds"], audit["candidates"]) != (787_794, 61_686_908):
        raise ValueError(
            "Pilot row counts differ from the original full-run preparation"
        )
    return audit


def make_weights(audit, prepared):
    files = sorted((RAW_TRAIN / "impressions").glob("*.parquet"))
    model = lgb.Booster(model_file=str(CODE / "density.txt"))
    features = summarize(files).sort("feed_id")
    importance = normalized_weight(origin_probability(model, features))
    if len(features) != audit["feeds"] or not np.isfinite(importance).all():
        raise ValueError("Incomplete or invalid feed weights")
    frame = features.select("feed_id").with_columns(pl.Series("importance", importance))
    weights = SCRATCH / "weights.parquet"
    frame.write_parquet(weights, compression="zstd")

    positives = (
        pl.scan_parquet(files)
        .select("feed_id", pl.col("target").list.sum().alias("positives"))
        .sort("feed_id")
        .collect()
    )
    if not positives.select("feed_id").equals(features.select("feed_id")):
        raise ValueError("Positivity diagnostics do not cover the weighted feeds")
    clicks = positives["positives"].to_numpy()
    held = summarize(sorted((prepared / "val/impressions").glob("*.parquet"))).filter(
        pl.col("timestamp") > 1790233728
    )
    columns = (
        "candidate_count",
        "category_count",
        "history_length",
        "f3_mean",
        "f4_std",
        "f5_std",
    )
    report = {
        "weights_sha256": digest(weights),
        "weights_min_max": [float(importance.min()), float(importance.max())],
        "weights_effective_feeds": float(
            importance.sum(dtype=np.float64) ** 2
            / np.square(importance, dtype=np.float64).sum()
        ),
        "unweighted_positive_feed_rate": float((clicks > 0).mean()),
        "weighted_positive_feed_rate": float(
            np.average(clicks > 0, weights=importance)
        ),
        "unweighted_positives_per_feed": float(clicks.mean()),
        "weighted_positives_per_feed": float(np.average(clicks, weights=importance)),
        "unweighted_candidate_positive_rate": float(
            clicks.sum() / features["candidate_count"].sum()
        ),
        "weighted_candidate_positive_rate": float(
            (importance * clicks).sum()
            / np.dot(importance, features["candidate_count"])
        ),
        "late_feeds_for_distribution_check": held.height,
        "covariates": {},
    }
    for name in columns:
        source, val = (
            features[name].to_numpy().astype(float),
            held[name].to_numpy().astype(float),
        )
        finite = np.isfinite(source)
        report["covariates"][name] = {
            "production": float(source[finite].mean()),
            "weighted_production": float(
                np.average(source[finite], weights=importance[finite])
            ),
            "late": float(val[np.isfinite(val)].mean()),
        }
    write_json(WORK / "density-weights-report.json", report)
    print(json.dumps({"density_weights": report}), flush=True)
    return weights


def main():
    inputs = Path("/kaggle/input")
    (archive,) = inputs.rglob("competition.zip")
    (prior_map,) = inputs.rglob("prior-map.json")
    (campaign,) = inputs.rglob("campaign.json")
    prepared, original = prior_map.parent, campaign.parent
    fitting = json.loads((CODE / "density-fit.json").read_text())
    if digest(CODE / "density.txt") != fitting["model_sha256"]:
        raise ValueError("Frozen density model differs from local fit manifest")
    if (
        json.loads(campaign.read_text())["state"] != "completed"
        or not torch.cuda.is_available()
    ):
        raise RuntimeError("Need completed r02 and CUDA")
    devices = list(range(min(2, torch.cuda.device_count())))
    info = {
        "state": "running",
        "phase": "staging",
        "r02_campaign_sha256": digest(campaign),
        "domain_model_sha256": fitting["model_sha256"],
        "devices": [torch.cuda.get_device_name(index) for index in devices],
    }

    def save():
        write_json(WORK / "density-pilot.json", info)

    save()
    try:
        info["audit"] = stage_production(archive, prepared, fitting)
        weights = make_weights(info["audit"], prepared)
        priors = prepared / "priors/item_priors.parquet"
        info["phase"] = "paired_training"
        save()

        def worker(arm, device, child):
            env = dict(
                os.environ, CUDA_VISIBLE_DEVICES=str(device), PYTHONPATH=str(CODE)
            )
            production = WORK / "production" / arm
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
                    "train_density.py",
                    [
                        "--main-root",
                        original,
                        "--prepared",
                        prepared,
                        "--raw",
                        RAW_TRAIN,
                        "--weights",
                        weights,
                        "--output",
                        production,
                        "--arm",
                        arm,
                    ],
                    "production",
                )
                launch(
                    "neural_train.py",
                    [
                        "train",
                        "--raw",
                        prepared / "val",
                        "--features",
                        prepared / "features/val",
                        "--prior-table",
                        priors,
                        "--checkpoint",
                        production / "warm.pt",
                        "--output",
                        run,
                        "--epochs",
                        8,
                        "--patience",
                        9,
                        "--schedule-epochs",
                        20,
                        "--batch-size",
                        64,
                        "--learning-rate",
                        0.0001,
                        "--seed",
                        666,
                        "--loss",
                        "listnet",
                        "--device",
                        "cuda",
                        "--threads",
                        2,
                    ],
                    "randomized",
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
                        priors,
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
                    ],
                    "test_scores",
                )
            return json.loads((production / "production.json").read_text())

        control, density = run_seed_jobs(ARMS, devices, worker)
        for key in (
            "steps",
            "counts",
            "ordered_feed_sha256",
            "initial_cuda_rng",
            "final_cuda_rng",
            "source_checkpoint_sha256",
            "weights_sha256",
        ):
            if control[key] != density[key]:
                raise ValueError(f"Paired continuation mismatch for {key}")
        info["phase"] = "evaluation"
        save()
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(CODE / "assess_density.py"),
                "--main",
                str(original),
                "--runs",
                str(WORK / "runs"),
                "--output",
                str(WORK / "comparison"),
                "--template",
                str(prepared / "sample_submission.parquet"),
                "--metadata",
                str(prepared / "val/impressions"),
            ],
            check=True,
        )
        info.update(state="completed", phase="completed")
        save()
    except BaseException as exc:
        info.update(state="failed", error=repr(exc))
        save()
        raise


if __name__ == "__main__":
    main()
