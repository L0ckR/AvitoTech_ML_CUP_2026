"""Stage the 64-shard experiment and run the matched late-interaction arms."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

from assess_interaction import ARMS, assess
from compare import digest
from kaggle_neural import run_seed_jobs
from leader_stage import SCRATCH, stage_raw
from model import from_checkpoint
from neural_data import FeedData, collate_feeds
from neural_model import HistoryRanker
from neural_prepare import write_json
from train_interaction import BATCH, EVENTS, SEED

CODE = Path(__file__).resolve().parent
WORK = Path("/kaggle/working")


def worst_shape(raw, features, anchor, prior):
    files = sorted((raw / "impressions").glob("*.parquet"))
    maximum_history = anchor["model_params"]["history_limit"]
    widths = pl.concat([
        pl.scan_parquet(part).select(
            pl.lit(part.name).alias("part"), "feed_id",
            pl.col("item_id").list.len().alias("candidates"),
            pl.col("history__category_id").list.len().clip(upper_bound=maximum_history).alias("history"),
        ) for part in files
    ]).collect()
    extremes = [
        widths.sort([kind, "feed_id"], descending=[True, False]).row(0, named=True)
        for kind in ("candidates", "history")
    ]
    samples = {}
    for part in sorted({row["part"] for row in extremes}):
        data = FeedData(
            raw, files=[raw / "impressions" / part], features=features / part,
            prior_table=prior, history_limit=maximum_history, feature_names=anchor["feature_names"],
        )
        data.set_normalization(anchor["normalization"])
        for row in (row for row in extremes if row["part"] == part):
            index, = np.flatnonzero(data.feeds["feed_id"].to_numpy() == row["feed_id"])
            samples[row["feed_id"]] = data[index]
    batch = collate_feeds([samples[extremes[i % 2]["feed_id"]] for i in range(BATCH)])
    if (
        batch["position"].shape != (BATCH, extremes[0]["candidates"])
        or batch["history_padding"].shape != (BATCH, extremes[1]["history"])
    ):
        raise ValueError("Wrong reconstructed maximum padded training shape")
    return batch, {"max_candidate_feed": extremes[0], "max_history_feed": extremes[1]}


def parity(anchor, batch, seed=SEED):
    base = HistoryRanker(**anchor["model_params"])
    base.load_state_dict(anchor["state_dict"], strict=True)
    grown = from_checkpoint(anchor, seed=seed, event_limit=EVENTS)
    with torch.inference_mode():
        reference, candidate = base.eval()(batch), grown.eval()(batch)
    torch.testing.assert_close(candidate, reference, rtol=0, atol=0)
    return {"max_abs_logit_delta": (candidate - reference).abs().max().item(),
            "added_parameters": sum(parameter.numel() for parameter in grown.interaction.parameters())}


def main():
    inputs = Path("/kaggle/input")
    archive, = inputs.rglob("competition.zip")
    prior_map, = inputs.rglob("prior-map.json")
    campaign, = inputs.rglob("campaign.json")
    sid_submission, = inputs.rglob("submission-sid-next-r02.parquet")
    prepared, original = prior_map.parent, campaign.parent
    config = json.loads((CODE / "build.json").read_text())
    seed = config.get("seed", SEED)
    anchor_path = original / f"seed-{seed}" / "pretrained.pt"
    anchor_run = anchor_path.parent / "run.json"
    sid_policy = CODE / "sid-policy.parquet"
    if (
        digest(sid_policy) != config["sid_policy_sha256"]
        or digest(sid_submission) != config["sid_test_sha256"]
        or json.loads(campaign.read_text())["state"] != "completed"
        or ("r02_campaign_sha256" in config and digest(campaign) != config["r02_campaign_sha256"])
        or ("anchor_sha256" in config and digest(anchor_path) != config["anchor_sha256"])
        or ("anchor_run_sha256" in config and digest(anchor_run) != config["anchor_run_sha256"])
        or ("preparation_sha256" in config and digest(prepared / "preparation.json") != config["preparation_sha256"])
        or ("prior_map_sha256" in config and digest(prior_map) != config["prior_map_sha256"])
        or not torch.cuda.is_available()
    ):
        raise RuntimeError("Need the pinned, completed r02 and SID inputs with CUDA")
    devices = list(range(min(len(ARMS), torch.cuda.device_count())))
    journal = {"state": "running", "phase": "staging", "campaign_sha256": digest(campaign),
               "build": config, "seed": seed, "devices": [torch.cuda.get_device_name(i) for i in devices]}

    def save(**details):
        journal.update(details)
        write_json(WORK / "late-interaction-pilot.json", journal)

    save()
    try:
        journal["audit"] = stage_raw(archive, prepared)
        torch.set_num_threads(2)
        anchor = torch.load(anchor_path, weights_only=True, map_location="cpu")
        raw = SCRATCH / "train"
        batch, shape = worst_shape(raw, prepared / "features/train", anchor, prepared / "priors/item_priors.parquet")
        memory_batch = SCRATCH / "late-interaction-worst.pt"
        torch.save(batch, memory_batch)
        exact = parity(anchor, batch, seed=seed)
        del batch, anchor
        save(phase="paired_training", anchor_sha256=digest(anchor_path), worst_shape=shape, warm_parity=exact)

        def worker(arm, device, run):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), PYTHONPATH=str(CODE))
            with (WORK / f"{arm}.log").open("w") as log:
                run([
                    sys.executable, "-u", str(CODE / "train_interaction.py"),
                    "--arm", arm, "--seed", str(seed), "--original", str(original), "--prepared", str(prepared),
                    "--raw", str(raw), "--memory-batch", str(memory_batch),
                    "--output", str(WORK / "runs" / arm),
                ], env=env, log=log, phase="production_then_randomized")

        run_seed_jobs(ARMS, devices, worker)
        runs = [json.loads((WORK / "runs" / arm / "run.json").read_text()) for arm in ARMS]
        if any(run["seed"] != seed or run["state"] != "completed" for run in runs):
            raise ValueError("Wrong or incomplete seed in paired interaction results")
        for key in ("feeds", "steps", "feed_order_sha256", "checkpoint_sha256", "rng_start", "rng_end"):
            if runs[0]["production"][key] != runs[1]["production"][key]:
                raise ValueError(f"Unpaired production training: {key}")
        for key in ("fit_counts", "randomized_order_sha256", "randomized_rng_start", "randomized_rng_end"):
            if runs[0][key] != runs[1][key]:
                raise ValueError(f"Unpaired randomized training: {key}")
        save(phase="assessment")
        assess(original, WORK / "runs", WORK / "comparison", prepared, sid_policy, sid_submission)
        save(state="completed", phase="completed")
    except BaseException as exc:
        save(state="failed", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
