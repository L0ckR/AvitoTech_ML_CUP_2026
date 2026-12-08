"""Compare three randomized learning rates from identical width-256 production weights."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.production_coverage.full_compare import load_prediction, load_reference
from experiments.target_039.production_coverage.full_run import (
    randomized_data, train_randomized, write_predictions,
)
from experiments.target_039.wide_ranker.grow_checkpoint import PRIOR_SHA, build_model
from experiments.target_039.wide_ranker.train_pair import ObservedRandomizedFeeds, SEEDS, schedule_hash
from neural_prepare import write_json
from neural_train import amp_dtype

MULTIPLIERS = {"equal": 1.0, "scaled_80": 0.8, "scaled_55": 0.55}
BATCH, EPOCHS = 64, 2


def train_on_randomized(models, data, eligible, seed, args):
    observed = ObservedRandomizedFeeds(data)
    trace = train_randomized(models, observed, eligible, seed, args, lr_multipliers=MULTIPLIERS)
    visited = np.asarray(observed.visited).reshape(args.r_epochs, len(eligible))
    expected = np.sort(observed.ids[eligible])
    for epoch in visited:
        np.testing.assert_array_equal(np.sort(epoch), expected)
    return {
        **trace, "fit_feeds": len(eligible), "feed_visits": visited.size,
        "schedule_sha256": schedule_hash(visited),
        "epoch_schedule_sha256": [schedule_hash(epoch) for epoch in visited],
    }


def trial(seed, checkpoint, data, eligible, held, expected, output, settings, earlier):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["training_phase"] != "P" or state["epoch"] != 0 or state["model_params"]["width"] != 256:
        raise ValueError("Expected the existing wide production checkpoint from v1")
    if digest(checkpoint) != earlier["files"]["wide/model-P.pt"]:
        raise ValueError("Existing production checkpoint bytes differ from v1")
    models = {name: build_model(state).to(settings.device) for name in MULTIPLIERS}
    trace = train_on_randomized(models, data, eligible, seed, settings)
    fields = ("feed_visits", "fit_feeds", "updates", "schedule_sha256", "epoch_schedule_sha256")
    if any(trace[key] != earlier["randomized"][key] for key in fields):
        raise ValueError("The actual randomized data schedule differs from v1")
    folder = output / f"seed-{seed}"
    files = write_predictions(models, "R", data, held, folder, settings)
    for relative, sha in files.items():
        load_prediction(folder / relative, expected)
        if digest(folder / relative) != sha:
            raise ValueError("Recorded prediction bytes differ from the actual scores")
    for name, model in models.items():
        path = folder / name / "model-R.pt"
        torch.save(
            {**state, "state_dict": {key: val.detach().cpu() for key, val in model.state_dict().items()},
             "training_phase": "R", "epoch": EPOCHS, "randomized_rate_multiplier": MULTIPLIERS[name]},
            path,
        )
        files[str(path.relative_to(folder))] = digest(path)
    result = {
        "checkpoint_sha256": digest(checkpoint), "seed": seed,
        "training_dtype": str(amp_dtype(settings.device)), "files": files, **trace,
    }
    write_json(folder / "receipt.json", result)
    print(json.dumps({"seed_completed": seed, "fits": trace["fit_feeds"], "updates": trace["updates"]}), flush=True)
    return result


def run(args):
    if not torch.cuda.is_available() or amp_dtype("cuda") != torch.float16:
        raise ValueError("Use a GPU with the same FP16 recipe as the original trial")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    prior = args.prepared / "priors/item_priors.parquet"
    if digest(prior) != PRIOR_SHA:
        raise ValueError("Canonical normalizer and prior table required")
    width_run = json.loads((args.width / "width-execution.json").read_text())
    if width_run["state"] != "completed" or width_run["accelerator"] != torch.cuda.get_device_name(0):
        raise ValueError("Expected the finished source run and the same GPU type")
    args.output.mkdir(parents=True, exist_ok=True)
    journal_file = args.output / "rate-execution.json"
    journal = {
        "state": "running", "source_execution_sha256": digest(args.width / "width-execution.json"),
        "accelerator": torch.cuda.get_device_name(0), "multipliers": MULTIPLIERS, "seeds": {},
    }
    write_json(journal_file, journal)
    try:
        expected, _, _, _, _, _ = load_reference(args.prepared / "val", args.r02, args.sid)
        first_checkpoint = args.width / f"seed-{SEEDS[0]}/wide/model-P.pt"
        state = torch.load(first_checkpoint, map_location="cpu", weights_only=True)
        randomized, eligible, held = randomized_data(args.prepared, state)
        settings = SimpleNamespace(device="cuda", batch_size=BATCH, r_epochs=EPOCHS)
        for seed in SEEDS:
            journal["seeds"][str(seed)] = trial(
                seed, args.width / f"seed-{seed}/wide/model-P.pt", randomized, eligible, held,
                expected, args.output, settings, width_run["seeds"][str(seed)],
            )
            write_json(journal_file, journal)
        journal["state"] = "completed"
    except Exception as error:
        journal.update(state="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(journal_file, journal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("prepared", "r02", "sid", "width", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    run(parser.parse_args())
