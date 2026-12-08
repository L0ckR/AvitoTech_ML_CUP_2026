"""Continue and adapt two r02 widths on the same complete feeds."""

import argparse
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from experiments.neural_fulltrain_20261117.compare import digest, ordinal
from experiments.target_039.production_coverage.full_compare import load_prediction, load_reference
from experiments.target_039.production_coverage.full_run import (
    BOUNDS, SynchronizedSteps, finished, randomized_data, train_randomized, update_counter, write_predictions,
)
from experiments.target_039.production_coverage.full_stage import stage
from experiments.target_039.wide_ranker import grow_checkpoint as growth
from neural_data import collate_feeds
from neural_prepare import write_json
from neural_train import amp_dtype

SEEDS = (666, 42)
WIDTHS = {"narrow": 128, "wide": 256}
PARAMETER_COUNTS = {"narrow": 723457, "wide": 2429953}
P_LEARNING_RATE = 0.0001
SYMMETRY_BREAK = 0.05
STEPS_PER_PRODUCTION_LOG = 64


def schedule_hash(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def load_original(root, seed):
    path = root / f"seed-{seed}/pretrained.pt"
    continuation = root / f"seed-{seed}/pretrain-last.pt"
    source_sha = digest(path)
    if source_sha != growth.ANCHOR_SHA[seed]:
        raise ValueError("Starting model must be the original archived r02 seed")
    anchor = torch.load(path, map_location="cpu", weights_only=True)
    archive = torch.load(continuation, map_location="cpu", weights_only=True)
    if (
        (anchor["epoch"], anchor["model_params"]["width"], anchor["model_params"]["history_limit"]) != (0, 128, 256)
        or (archive["pretrain_epoch"], archive["config"]["seed"], archive["config"]["loss"],
            len(archive["production"]["parts"])) != (1, seed, "listnet", 512)
        or any(archive[key] != anchor[key] for key in ("model_params", "feature_names", "normalization"))
        or set(anchor["state_dict"]) != set(archive["state_dict"])
        or any(not torch.equal(value, archive["state_dict"][key]) for key, value in anchor["state_dict"].items())
    ):
        raise ValueError("Production weights and position archive must have the same source")
    return anchor, archive["position_bias_state"], source_sha, digest(continuation)


def make_models(anchor, seed, device):
    states = {"narrow": anchor, "wide": growth.grow_checkpoint(anchor, SYMMETRY_BREAK, seed)}
    models = {name: growth.build_model(state).to(device) for name, state in states.items()}
    if {name: sum(p.numel() for p in model.parameters()) for name, model in models.items()} != PARAMETER_COUNTS:
        raise ValueError("Unexpected number of ranker parameters")
    return models


def train_production_pair(models, position_state, data, plan, device, seed):
    position = torch.nn.Embedding(len(BOUNDS) + 1, 1).to(device)
    position.load_state_dict(position_state, strict=True)
    position.requires_grad_(False)
    position_before = position.weight.detach().clone()
    branches = {}
    for name, model in models.items():
        model.train()
        parameters = list(model.parameters())
        optimizer = torch.optim.AdamW(parameters, lr=P_LEARNING_RATE, weight_decay=0.01)
        branches[name] = SimpleNamespace(model=model, position=position, optimizer=optimizer, parameters=parameters)

    order = np.asarray(plan["wide"], dtype=np.int64)
    all_ids = data.ids
    planned_ids = all_ids[order]
    if order.ndim != 2 or np.unique(planned_ids).size != planned_ids.size:
        raise ValueError("Production schedule must visit each selected feed once")
    expected = plan["audit"]
    if (
        schedule_hash(planned_ids) != expected["wide_schedule_sha256"]
        or (len(planned_ids), planned_ids.size) != (expected["steps_per_arm"], expected["feed_exposures_per_arm"])
    ):
        raise ValueError("Production plan or ID ordering differs from staging")

    torch.manual_seed(seed)
    trainer = SynchronizedSteps(device)
    sums = dict.fromkeys(models, 0.0)
    maxima = {"feeds": 0, "candidates": 0, "history": 0}
    candidate_visits = positive_visits = 0
    visited = []
    for indices in order:
        rows, ids = [], []
        for index in indices:
            rows.append(data[int(index)])
            ids.append(all_ids[index])
        batch = collate_feeds(rows)
        if "position" not in batch:
            raise ValueError("Missing original positions in production fit")
        candidate_visits += int((~batch["candidate_padding"]).sum())
        positive_visits += int(batch["target"].sum())
        batch_size, candidates = batch["candidate_padding"].shape
        sizes = {"feeds": batch_size, "candidates": candidates, "history": batch["history_padding"].shape[1]}
        maxima = {key: max(maxima[key], value) for key, value in sizes.items()}
        moved = {key: value.to(device) for key, value in batch.items()}
        for name, loss in trainer.step(branches, {name: moved for name in models}).items():
            sums[name] += loss
        visited.extend(ids)
        done = trainer.successful
        if done == 1 or done % STEPS_PER_PRODUCTION_LOG == 0 or done == len(order):
            print(json.dumps({"seed": seed, "phase": "production", "steps": done, "total": len(order),
                              "shape": sizes, "overflow_retries": trainer.retries}), flush=True)
    counters = {name: update_counter(branch.optimizer) for name, branch in branches.items()}
    actual_schedule = schedule_hash(visited)
    if (
        trainer.successful != len(order) or set(counters.values()) != {len(order)}
        or (candidate_visits, positive_visits) != (expected["candidate_exposures_per_arm"], expected["positive_exposures_per_arm"])
        or actual_schedule != expected["wide_schedule_sha256"]
        or not torch.equal(position_before, position.weight)
    ):
        raise ValueError("Production updates, feed counts, labels or position weights differ")
    return {
        "updates": trainer.successful, "overflow_retries": trainer.retries,
        "feed_visits": len(visited), "unique_feeds": int(np.unique(visited).size),
        "schedule_sha256": actual_schedule, "optimizer_steps": counters,
        "mean_listnet": {name: total / trainer.successful for name, total in sums.items()},
        "position_frozen": True, "max_batch_shape": maxima,
        "candidate_visits": candidate_visits, "positive_visits": positive_visits,
    }


class ObservedRandomizedFeeds:
    def __init__(self, data):
        self.data = data
        self.offsets = data.offsets
        self.ids = data.feeds["feed_id"].to_numpy()
        self.visited = []

    def __getitem__(self, index):
        example = self.data[index]
        self.visited.append(self.ids[index])
        return example


def train_randomized_pair(models, data, eligible, seed, args):
    observed = ObservedRandomizedFeeds(data)
    trace = train_randomized(models, observed, eligible, seed, args)
    expected = np.sort(observed.ids[eligible])
    epochs = np.asarray(observed.visited).reshape(args.r_epochs, len(eligible))
    expected_steps = (len(eligible) + args.batch_size - 1) // args.batch_size
    if trace["updates"] != args.r_epochs * expected_steps:
        raise ValueError("Randomized arms did not apply the fixed number of updates")
    for cohort in epochs:
        np.testing.assert_array_equal(np.sort(cohort), expected)
    return {
        **trace, "fit_feeds": len(eligible), "feed_visits": epochs.size,
        "schedule_sha256": schedule_hash(epochs),
        "epoch_schedule_sha256": [schedule_hash(epoch) for epoch in epochs],
    }


def save_checkpoints(models, phase, directory, anchor, epoch):
    hashes = {}
    for arm, model in models.items():
        path = directory / arm / f"model-{phase}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".pt.partial")
        state = {
            **anchor, "model_params": {**anchor["model_params"], "width": WIDTHS[arm]},
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "epoch": epoch, "training_phase": phase,
        }
        torch.save(state, temporary)
        temporary.replace(path)
        hashes[str(path.relative_to(directory))] = digest(path)
    return hashes


def score_phase(models, phase, randomized, held, directory, args, expected):
    paths = write_predictions(models, phase, randomized, held, directory, args)
    for relative, sha in paths.items():
        path = directory / relative
        load_prediction(path, expected)
        if digest(path) != sha:
            raise ValueError("Prediction file changed after it was written")
    return paths


def initial_audit(directory, expected):
    forecasts = {arm: load_prediction(directory / arm / "validation-init.parquet", expected) for arm in WIDTHS}
    feed, item = (expected[key].to_numpy() for key in ("feed_id", "item_id"))
    narrow, wide = (forecasts[arm]["score"].to_numpy() for arm in WIDTHS)
    np.testing.assert_allclose(narrow, wide, atol=2e-5, rtol=1e-5)
    first = ordinal(feed, item, narrow)
    second = ordinal(feed, item, wide)
    return {
        "max_abs_logit_difference": float(np.max(abs(narrow - wide))),
        "different_candidate_ranks": int(np.count_nonzero(first != second)),
        "feeds": len(np.unique(feed)), "candidates": len(feed),
    }


def seed_run(args, seed, data, plan, randomized, eligible, held, expected, original):
    anchor, position_state, source_sha, archive_sha = original
    directory = args.output / f"seed-{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    inputs = {
        "source_sha256": source_sha, "position_archive_sha256": archive_sha,
        "runner_sha256": digest(Path(__file__)), "growth_sha256": digest(Path(growth.__file__)),
        "prior_sha256": growth.PRIOR_SHA, "plan": plan["audit"],
        "batch_size": args.batch_size, "r_epochs": args.r_epochs, "training_dtype": str(amp_dtype(args.device)),
        "p_learning_rate": P_LEARNING_RATE, "symmetry_break": SYMMETRY_BREAK,
    }
    if receipt := finished(directory, "completed", inputs):
        return receipt
    p_receipt = finished(directory, "production", inputs)
    if p_receipt:
        checkpoints = {arm: torch.load(directory / arm / "model-P.pt", map_location="cpu", weights_only=True) for arm in WIDTHS}
        if {arm: state["model_params"]["width"] for arm, state in checkpoints.items()} != WIDTHS:
            raise ValueError("Resumed checkpoint widths differ from the paired arms")
        models = {arm: growth.build_model(state).to(args.device) for arm, state in checkpoints.items()}
    else:
        models = make_models(anchor, seed, args.device)
        initial_files = score_phase(models, "init", randomized, held, directory, args, expected)
        parity = initial_audit(directory, expected)
        p_training = train_production_pair(models, position_state, data, plan, args.device, seed)
        p_files = score_phase(models, "P", randomized, held, directory, args, expected)
        p_files.update(save_checkpoints(models, "P", directory, anchor, 0))
        p_receipt = {"inputs": inputs, "initial": parity, "training": p_training, "files": {**initial_files, **p_files}}
        write_json(directory / "production.json", p_receipt)
    r_training = train_randomized_pair(models, randomized, eligible, seed, args)
    r_files = score_phase(models, "R", randomized, held, directory, args, expected)
    r_files.update(save_checkpoints(models, "R", directory, anchor, args.r_epochs))
    receipt = {
        "inputs": inputs, "initial": p_receipt["initial"], "production": p_receipt["training"],
        "randomized": r_training, "files": {**p_receipt["files"], **r_files},
    }
    write_json(directory / "completed.json", receipt)
    return receipt


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    started = time.monotonic()
    journal = {"state": "running", "phase": "input_audit", "seeds": {},
               "widths": WIDTHS, "parameters": PARAMETER_COUNTS}
    receipt = args.output / "width-execution.json"
    write_json(receipt, journal)
    try:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the paired pilot")
        if args.device == "cuda":
            journal["accelerator"] = torch.cuda.get_device_name(0)
        if digest(args.prepared / "priors/item_priors.parquet") != growth.PRIOR_SHA:
            raise ValueError("Use the canonical randomized prior table")
        originals = {seed: load_original(args.r02, seed) for seed in SEEDS}
        first = originals[SEEDS[0]][0]
        for key in ("model_params", "feature_names", "normalization"):
            if any(state[0][key] != first[key] for state in originals.values()):
                raise ValueError(f"Original seeds must have common configuration for {key}")
        expected, _, _, _, _, hashes = load_reference(args.prepared / "val", args.r02, args.sid)
        randomized, eligible, held = randomized_data(args.prepared, first)
        part_names = json.loads(args.parts.read_text())
        journal.update(phase="staging", references=hashes)
        write_json(receipt, journal)
        data, plans, staging = stage(
            args.archive, args.prepared, args.work, SEEDS, args.exposures, args.batch_size,
            feature_names=first["feature_names"], normalization=first["normalization"], part_names=part_names,
        )
        journal.update(phase="training", staging=staging)
        write_json(receipt, journal)
        for seed in SEEDS:
            journal["seeds"][str(seed)] = seed_run(
                args, seed, data, plans[seed], randomized, eligible, held, expected, originals[seed],
            )
            write_json(receipt, journal)
        journal.update(state="completed", phase="done")
    except Exception as error:
        journal.update(state="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        journal["elapsed_seconds"] = time.monotonic() - started
        write_json(receipt, journal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("archive", "prepared", "r02", "sid", "parts", "work", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--exposures", type=int, default=65_536)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--r-epochs", type=int, default=2)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if min(args.exposures, args.batch_size, args.r_epochs, args.threads) <= 0:
        parser.error("Exposure budget, batch size, epochs and threads must be positive")
    run(args)
