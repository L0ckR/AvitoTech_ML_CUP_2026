"""Run matched depth arms after checking common archive keys and maximum batch shape."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

from assess_depth import ARMS, assess
from compare import digest
from grow_checkpoint import grow, make_model
from kaggle_density import RAW_TRAIN, SCRATCH, WORK, make_weights, stage_production
from kaggle_neural import run_seed_jobs
from neural_data import FeedData, collate_feeds
from neural_prepare import write_json
from train_density import BOUNDS, SEED
from train_depth import BATCH

CODE = Path(__file__).resolve().parent


def resolve_anchor(config, inputs, original):
    base = original / f"seed-{SEED}"
    checkpoint = base / "pretrained.pt"
    pretraining = json.loads((base / "run.json").read_text())["pretraining"]
    if pretraining["position_upper_bounds"] != BOUNDS:
        raise ValueError("Unknown production position buckets")
    offsets = pretraining["position_bias"]
    density = None
    if config["anchor"] == "density":
        (prior,) = inputs.rglob("density-pilot.json")
        density = prior.parent
        journal = json.loads(prior.read_text())
        comparison = json.loads((density / "comparison/report.json").read_text())
        production = json.loads(
            (density / "production/density/production.json").read_text()
        )
        if (
            journal["state"] != "completed"
            or comparison["state"] != "completed"
            or not comparison["suggested_pilot_gain"]
            or journal["r02_campaign_sha256"] != digest(original / "campaign.json")
            or journal["domain_model_sha256"] != digest(CODE / "density.txt")
            or production["source_checkpoint_sha256"] != digest(checkpoint)
        ):
            raise ValueError(
                "The pinned weighted pilot does not qualify as a common anchor"
            )
        checkpoint = density / "production/density/warm.pt"
        offsets = production["absolute_bias"]
    return checkpoint, offsets, density


def weights_for_anchor(density, audit, prepared):
    if density is not None:
        path = Path(make_weights(audit, prepared))
        previous = json.loads(
            (density / "production/density/production.json").read_text()
        )
        if digest(path) != previous["weights_sha256"]:
            raise ValueError("Weights differ from the pinned density pilot")
        return path
    path = SCRATCH / "uniform-weights.parquet"
    feeds = (
        pl.scan_parquet(sorted((RAW_TRAIN / "impressions").glob("*.parquet")))
        .select("feed_id", pl.lit(1.0, dtype=pl.Float32).alias("importance"))
        .sort("feed_id")
        .collect()
    )
    if feeds.height != audit["feeds"] or feeds["feed_id"].n_unique() != audit["feeds"]:
        raise ValueError("Uniform weights do not cover the matched source feeds")
    feeds.write_parquet(path, compression="zstd")
    return path


def worst_shape_batch(raw, prepared, checkpoint, prior, batch_size):
    files = sorted((raw / "impressions").glob("*.parquet"))
    history_limit = checkpoint["model_params"]["history_limit"]
    width = pl.concat(
        [
            pl.scan_parquet(part).select(
                pl.lit(part.name).alias("part"),
                "feed_id",
                pl.col("item_id").list.len().alias("candidates"),
                pl.col("history__category_id")
                .list.len()
                .clip(upper_bound=history_limit)
                .alias("history"),
            )
            for part in files
        ]
    ).collect()
    widest = width.sort(["candidates", "feed_id"], descending=[True, False]).row(
        0, named=True
    )
    longest = width.sort(["history", "feed_id"], descending=[True, False]).row(
        0, named=True
    )
    extremes = {}
    for part in sorted({widest["part"], longest["part"]}):
        data = FeedData(
            raw,
            history_limit=history_limit,
            files=[raw / "impressions" / part],
            features=prepared / "features/train" / part,
            feature_names=checkpoint["feature_names"],
            prior_table=prior,
        )
        data.set_normalization(checkpoint["normalization"])
        ids = data.feeds["feed_id"].to_numpy()
        for row in (widest, longest):
            if row["part"] == part:
                (i,) = np.flatnonzero(ids == row["feed_id"])
                extremes[row["feed_id"]] = data[i]
    batch = collate_feeds(
        [extremes[(widest, longest)[i % 2]["feed_id"]] for i in range(batch_size)]
    )
    if batch["position"].shape != (batch_size, widest["candidates"]) or batch[
        "history_padding"
    ].shape != (batch_size, longest["history"]):
        raise ValueError("Could not reconstruct the audited worst padded batch")
    return batch, {"max_candidate_feed": widest, "max_history_feed": longest}


def main():
    inputs = Path("/kaggle/input")
    (archive,) = inputs.rglob("competition.zip")
    (prior_map,) = inputs.rglob("prior-map.json")
    (campaign,) = inputs.rglob("campaign.json")
    prepared, original = prior_map.parent, campaign.parent
    config = json.loads((CODE / "depth-build.json").read_text())
    fitting = json.loads((CODE / "density-fit.json").read_text())
    if digest(CODE / "density.txt") != fitting["model_sha256"]:
        raise ValueError("Frozen density model differs from fit manifest")
    if digest(CODE / "sid-policy.parquet") != config["sid_policy_sha256"]:
        raise ValueError("Cached SID reference differs from the build")
    if (
        json.loads(campaign.read_text())["state"] != "completed"
        or not torch.cuda.is_available()
    ):
        raise RuntimeError("Need completed original r02 and CUDA")
    devices = list(range(min(2, torch.cuda.device_count())))
    info = {
        "state": "running",
        "phase": "staging",
        "build": config,
        "r02_campaign_sha256": digest(campaign),
        "devices": [torch.cuda.get_device_name(index) for index in devices],
    }

    def save():
        write_json(WORK / "depth-pilot.json", info)

    save()
    try:
        torch.set_num_threads(2)
        checkpoint, bias, density = resolve_anchor(config, inputs, original)
        info["anchor_checkpoint_sha256"] = digest(checkpoint)
        info["audit"] = stage_production(archive, prepared, fitting)
        weights = weights_for_anchor(density, info["audit"], prepared)
        priors = prepared / "priors/item_priors.parquet"
        anchor = torch.load(checkpoint, weights_only=True, map_location="cpu")
        deeper = grow(anchor, seed=SEED)
        paths = {arm: SCRATCH / f"start-{arm}.pt" for arm in ARMS}
        shutil.copy2(checkpoint, paths["depth2"])
        torch.save(deeper, paths["depth4"])
        offsets = SCRATCH / "position-offsets.json"
        write_json(offsets, bias)
        memory_path = SCRATCH / "worst-shape.pt"
        batch, shape = worst_shape_batch(RAW_TRAIN, prepared, anchor, priors, BATCH)
        torch.save(batch, memory_path)
        with torch.inference_mode():
            before = make_model(anchor).eval()(batch)
            after = make_model(deeper).eval()(batch)
        torch.testing.assert_close(before, after, rtol=0, atol=1e-6)
        info.update(
            phase="paired_training",
            checkpoint_sha256={arm: digest(path) for arm, path in paths.items()},
            common_weights_sha256=digest(weights),
            worst_shape={
                **shape,
                "max_initial_logit_delta": float((before - after).abs().max()),
            },
        )
        del batch, anchor, deeper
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
                    "train_depth.py",
                    [
                        "--checkpoint",
                        paths[arm],
                        "--prepared",
                        prepared,
                        "--raw",
                        RAW_TRAIN,
                        "--weights",
                        weights,
                        "--position",
                        offsets,
                        "--memory-batch",
                        memory_path,
                        "--output",
                        production,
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
                        BATCH,
                        "--learning-rate",
                        0.0001,
                        "--seed",
                        SEED,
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
                        "--batch-size",
                        BATCH,
                    ],
                    "test_scores",
                )
            return json.loads((production / "production.json").read_text())

        shallow, deep = run_seed_jobs(ARMS, devices, worker)
        for key in (
            "steps",
            "counts",
            "ordered_feed_sha256",
            "initial_cuda_rng",
            "weights_sha256",
            "position_sha256",
        ):
            if shallow[key] != deep[key]:
                raise ValueError(f"Depth experiment lost matching for {key}")
        if (shallow["layers"], deep["layers"]) != (2, 4):
            raise ValueError("Unexpected depth branch")
        for arm, result in zip(ARMS, (shallow, deep)):
            if result["checkpoint_sha256"] != info["checkpoint_sha256"][arm]:
                raise ValueError(f"Checkpoint changed before training the {arm} arm")
        info["phase"] = "evaluation"
        save()
        assess(
            original,
            WORK / "runs",
            WORK / "comparison",
            prepared / "sample_submission.parquet",
            prepared / "val/impressions",
            CODE / "sid-policy.parquet",
        )
        info.update(state="completed", phase="completed")
        save()
    except BaseException as exc:
        info.update(state="failed", error=repr(exc))
        save()
        raise


if __name__ == "__main__":
    main()
