"""Stage pinned Kaggle artifacts, build a common corpus, then run matched arms and evaluate."""
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from kaggle_neural import run_seed_jobs
from neural_prepare import write_json
from pilot_stage import SCRATCH, stage_raw
from pretrain import build_corpus
from run_arm import digest
from runner import ARMS, SEEDS, WARM_SHA256
from sid_data import load_assets

CODE = Path(__file__).resolve().parent
OUTPUT = Path("/kaggle/working")
INPUT = Path("/kaggle/input")


def assert_matched(runs):
    for seed in SEEDS:
        pair = {arm: json.loads((runs / arm / f"seed-{seed}" / "run.json").read_text()) for arm in ARMS}
        for key in ("state", "parameters", "asset_sha256", "starting_sha256", "initial_parameters_sha256",
                    "fit_initial_cuda_rng", "randomized_final_cuda_rng", "randomized_final_cpu_rng"):
            if len({record[key] for record in pair.values()}) != 1:
                raise ValueError(f"Arms differ on {key} at seed {seed}")
        if pair["rank_only"]["initial_parameters_sha256"] != pair["rank_only"]["after_aux_parameters_sha256"]:
            raise ValueError("Rank-only baseline changed before supervised adaptation")
        if len({r["after_aux_parameters_sha256"] for r in pair.values()}) != 3:
            raise ValueError("Auxiliary training produced identical model states")
        for key in ("seed", "examples", "steps", "epochs", "batch_size", "order_sha256", "corpus_sha256"):
            if pair["behavioral"]["auxiliary"][key] != pair["shuffled"]["auxiliary"][key]:
                raise ValueError(f"Unmatched auxiliary training on {key} at seed {seed}")
        for arm, record in pair.items():
            if record["state"] != "completed" or (record["config"]["arm"], record["config"]["seed"]) != (arm, seed):
                raise ValueError(f"Wrong completed result for {arm} seed {seed}")


def main():
    archive, = INPUT.rglob("competition.zip")
    campaign, = INPUT.rglob("campaign.json")
    preparation, = INPUT.rglob("prior-map.json")
    sid_pilot, = INPUT.rglob("sid-pilot.json")
    old = json.loads(sid_pilot.read_text())
    assets = sid_pilot.parent / "sid_assets.npz"
    warm = sid_pilot.parent / "runs/semantic/warm.pt"
    if (old["state"] != "completed" or old["main_sha256"] != digest(campaign)
            or old["asset_sha256"] != digest(assets) or digest(warm) != WARM_SHA256):
        raise ValueError("SID warm weights, codebook or baseline campaign provenance mismatch")
    prepared = preparation.parent
    corpus = SCRATCH / "next_item_corpus"
    runs = OUTPUT / "runs"
    devices = list(range(min(2, torch.cuda.device_count())))
    if not devices:
        raise RuntimeError("Next-item training requires CUDA")
    report = {"state": "running", "phase": "staging", "devices": [torch.cuda.get_device_name(i) for i in devices],
              "archived_warm_sha256": WARM_SHA256, "asset_sha256": digest(assets), "r02_sha256": digest(campaign)}
    def save():
        write_json(OUTPUT / "sid-next-item.json", report)
    save()
    try:
        report["audit"] = stage_raw(archive, prepared)
        report["phase"] = "building_corpus"
        save()
        print("Building shared next-item corpus from the 64 earlier production shards", flush=True)
        build_corpus(SCRATCH / "train", load_assets(assets), corpus)
        corpus_manifest = json.loads((corpus / "corpus.json").read_text())
        write_json(OUTPUT / "corpus.json", corpus_manifest)
        report["corpus_manifest_sha256"] = digest(corpus / "corpus.json")
        print(json.dumps({"corpus": corpus_manifest}), flush=True)
        report["phase"] = "paired_training"
        save()

        def worker(job, device, child):
            arm, seed = job
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), PYTHONPATH=str(CODE))
            cmd = [sys.executable, "-u", CODE / "runner.py", "--warm", warm, "--assets", assets,
                   "--corpus", corpus, "--prepared", prepared, "--output", runs / arm / f"seed-{seed}",
                   "--arm", arm, "--seed", seed]
            with (OUTPUT / f"{arm}-{seed}.log").open("w") as log:
                child(list(map(str, cmd)), env=env, log=log, phase="training")
        # The two paired arms of a seed can run on separate devices. A one-GPU
        # session follows the same queue and uses the same model/data seeds.
        jobs = [(arm, seed) for seed in SEEDS for arm in ("behavioral", "shuffled")]
        jobs.extend(("rank_only", seed) for seed in SEEDS)
        run_seed_jobs(jobs, devices, worker)
        assert_matched(runs)
        report["phase"] = "assessing"
        save()
        cmd = [sys.executable, "-u", CODE / "assess_next.py", "--main", campaign.parent,
               "--runs", runs, "--metadata", prepared / "val/impressions", "--template",
               prepared / "sample_submission.parquet", "--rank-only", sid_pilot.parent / "runs/semantic",
               "--output", OUTPUT / "comparison"]
        subprocess.run(list(map(str, cmd)), check=True)
        report.update(state="completed", phase="completed")
        save()
    except BaseException as exc:
        report.update(state="failed", error=repr(exc))
        save()
        raise


if __name__ == "__main__":
    main()
