"""Train paired r02 widths on a shared prefix followed by distinct or repeated feeds."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.production_coverage.full_compare import load_reference
from experiments.target_039.production_coverage.full_run import (
    BOUNDS, SynchronizedSteps, finished, paired_batches, randomized_data, train_randomized, update_counter,
)
from experiments.target_039.production_coverage.full_stage import REPEATS, stage
from experiments.target_039.wide_ranker.grow_checkpoint import PRIOR_SHA, build_model
from experiments.target_039.wide_ranker.train_pair import (
    ObservedRandomizedFeeds, PARAMETER_COUNTS, SEEDS, SYMMETRY_BREAK, WIDTHS,
    load_original, make_models, schedule_hash, score_phase,
)
from neural_data import collate_feeds
from neural_prepare import write_json
from neural_train import amp_dtype

LEARNING_RATES = {"narrow": 0.0001, "wide": 0.000055}
LR_MULTIPLIERS = {"narrow": 1.0, "wide": 0.55}
POLICIES = ("diverse", "repeat")
COMMON = {f"{width}_common": width for width in WIDTHS}
ARMS = {f"{width}_{policy}": (width, policy) for width in WIDTHS for policy in POLICIES}


def atomic_torch_save(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.partial")
    torch.save(state, temporary)
    temporary.replace(path)
    return digest(path)


def atomic_schedule(path, **values):
    temporary = path.with_suffix(".npz.partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **{name: np.asarray(ids, dtype="<i4") for name, ids in values.items()})
    temporary.replace(path)
    return digest(path)


def fingerprint(value):
    checksum = hashlib.sha256()

    def append(item):
        if isinstance(item, torch.Tensor):
            array = item.detach().cpu().contiguous().numpy()
            checksum.update(str((array.dtype.str, array.shape)).encode())
            checksum.update(array.tobytes())
        elif isinstance(item, dict):
            for key in sorted(item):
                checksum.update(repr(key).encode() + b"\0")
                append(item[key])
        elif isinstance(item, (tuple, list)):
            for element in item:
                append(element)
        else:
            checksum.update(repr(item).encode() + b"\0")

    append(value)
    return checksum.hexdigest()


def rng_state(device):
    return {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state() if device == "cuda" else None}


def restore_rng(state, device):
    torch.set_rng_state(state["cpu"])
    if device == "cuda":
        torch.cuda.set_rng_state(state["cuda"])


def make_branch(model, width, position, state=None):
    parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=LEARNING_RATES[width], weight_decay=0.01)
    if state is not None:
        optimizer.load_state_dict(deepcopy(state))
    model.train()
    return SimpleNamespace(model=model, position=position, optimizer=optimizer, parameters=parameters)


def fork_branches(common, state, device):
    branches, audit = {}, {}
    for width, original in common.items():
        reference = fingerprint(original.model.state_dict())
        moments = fingerprint(original.optimizer.state_dict())
        repeated = make_branch(deepcopy(original.model), width, original.position, original.optimizer.state_dict())
        if (
            fingerprint(repeated.model.state_dict()) != reference
            or fingerprint(repeated.optimizer.state_dict()) != moments
            or any(a.data_ptr() == b.data_ptr() for a, b in zip(original.parameters, repeated.parameters, strict=True))
        ):
            raise ValueError(f"Independent {width} fork did not preserve weights and AdamW state")
        for left, right in zip(original.optimizer.state.values(), repeated.optimizer.state.values(), strict=True):
            if any(left[key].data_ptr() == right[key].data_ptr() for key in left if isinstance(left[key], torch.Tensor)):
                raise ValueError(f"{width} fork shares optimizer tensor storage")
        branches[f"{width}_diverse"], branches[f"{width}_repeat"] = original, repeated
        audit[width] = {"model_sha256": reference, "optimizer_sha256": moments, "step": update_counter(original.optimizer)}
    restore_rng(state, device)
    if fingerprint(rng_state(device)) != fingerprint(state):
        raise ValueError("RNG state changed at the shared-prefix fork")
    return branches, audit


def score_and_save(branches, widths, phase, epoch, data, held, expected, directory, args, anchor):
    files = score_phase(branches, phase, data, held, directory, args, expected)
    for name, model in branches.items():
        relative = f"{name}/model-{phase}.pt"
        state = {
            **anchor, "model_params": {**anchor["model_params"], "width": WIDTHS[widths[name]]},
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "training_phase": phase, "epoch": epoch,
        }
        files[relative] = atomic_torch_save(directory / relative, state)
    return files


def validate_production_plan(data, plan, args):
    order = {"diverse": np.asarray(plan["wide"]), "repeat": np.asarray(plan["repeat"])}
    full_steps = args.exposures // args.batch_size
    prefix_steps = full_steps // REPEATS
    wanted = plan["audit"]
    for policy, indices in order.items():
        archive_name = "wide" if policy == "diverse" else policy
        if (
            indices.shape != (full_steps, args.batch_size)
            or schedule_hash(data.ids[indices]) != wanted[f"{archive_name}_schedule_sha256"]
        ):
            raise ValueError(f"Production {policy} order differs from the staged plan")
    diverse, repeat = (data.ids[indices] for indices in order.values())
    unique_repeat, repeat_count = np.unique(repeat, return_counts=True)
    if (
        not np.array_equal(diverse[:prefix_steps], repeat[:prefix_steps])
        or len(np.unique(diverse)) != args.exposures
        or len(unique_repeat) != args.exposures // REPEATS
        or not (repeat_count == REPEATS).all()
    ):
        raise ValueError("Expected one shared prefix and exact repetition of its feed IDs")
    return order, prefix_steps


def production_steps(branches, branch_policy, data, order, trainer, args, phase):
    policies = tuple(order)
    length = len(order[policies[0]])
    traces = {name: [] for name in policies}
    rows = dict.fromkeys(policies, 0)
    positives = dict.fromkeys(policies, 0)
    losses = dict.fromkeys(branches, 0.)
    previous_updates, previous_retries = trainer.successful, trainer.retries
    for step_index, sequence in enumerate(zip(*order.values(), strict=True), 1):
        if len(policies) == 1:
            batch = collate_feeds([data[int(i)] for i in sequence[0]])
            batch = {key: value.to(args.device) for key, value in batch.items()}
            batches = {policies[0]: batch}
        else:
            pair = paired_batches(data, *sequence, args.device)
            batches = {"diverse": pair["wide"], "repeat": pair["repeat"]}
        for policy, indices in zip(policies, sequence, strict=True):
            if "position" not in batches[policy]:
                raise ValueError("Production fit requires original candidate positions")
            traces[policy].append(data.ids[indices])
            rows[policy] += int((~batches[policy]["candidate_padding"]).sum())
            positives[policy] += int(batches[policy]["target"].sum())
        values = trainer.step(branches, {name: batches[branch_policy[name]] for name in branches})
        for name, loss in values.items():
            losses[name] += loss
        if step_index == 1 or step_index % 64 == 0 or step_index == length:
            print(json.dumps({
                "seed": args.seed, "phase": phase, "updates": trainer.successful,
                "phase_step": step_index, "total_phase_steps": length, "overflow_retries": trainer.retries,
            }), flush=True)
    if trainer.successful - previous_updates != length:
        raise ValueError(f"Wrong number of completed optimizer updates in {phase}")
    visited = {policy: np.stack(trace) for policy, trace in traces.items()}
    report = {
        "updates": length, "overflow_retries": trainer.retries - previous_retries,
        "candidate_visits": rows, "positive_visits": positives,
        "mean_listnet": {name: total / length for name, total in losses.items()},
    }
    return visited, report


def start_common(data, order, prefix_steps, randomized, held, expected, directory, args, inputs, anchor, position):
    source = make_models(anchor, args.seed, args.device)
    branches = {name: make_branch(model, name, position) for name, model in source.items()}
    # The function-preserving change is checked once on real held inputs before either optimizer is used.
    parity_batch = collate_feeds([randomized[int(i)] for i in held[:16]])
    parity_batch = {key: value.to(args.device) for key, value in parity_batch.items()}
    with torch.inference_mode():
        predictions = [model.eval()(parity_batch)[~parity_batch["candidate_padding"]].cpu().numpy() for model in source.values()]
    np.testing.assert_allclose(*predictions, atol=2e-5, rtol=1e-5)
    initial_difference = float(np.max(np.abs(predictions[0] - predictions[1])))
    for model in source.values():
        model.train()
    del parity_batch, predictions
    torch.manual_seed(args.seed)
    trainer = SynchronizedSteps(args.device)
    frozen_position = position.weight.detach().clone()
    visited, training = production_steps(
        branches, dict.fromkeys(branches, "common"), data, {"common": order["diverse"][:prefix_steps]},
        trainer, args, "common_production",
    )
    schedule = visited["common"]
    ending = {name: update_counter(branch.optimizer) for name, branch in branches.items()}
    if (
        set(ending.values()) != {prefix_steps}
        or not np.array_equal(schedule, data.ids[order["repeat"][:prefix_steps]])
        or not torch.equal(frozen_position, position.weight)
    ):
        raise ValueError("The common exposure phase did not reach the expected saved state")
    saved_rng = rng_state(args.device)
    state = {
        "optimizers": {name: branch.optimizer.state_dict() for name, branch in branches.items()},
        "rng": saved_rng, "scaler": trainer.scaler.state_dict() if trainer.scaler else None,
    }
    files = score_and_save(
        {f"{name}_common": branch.model for name, branch in branches.items()}, COMMON,
        "P65k", 0, randomized, held, expected, directory, args, anchor,
    )
    files["fork-state.pt"] = atomic_torch_save(directory / "fork-state.pt", state)
    files["common-fit-ids.npz"] = atomic_schedule(directory / "common-fit-ids.npz", feed_ids=schedule)
    receipt = {
        "state": "completed", "seed": args.seed, "inputs": inputs, "files": files,
        "common_prefix_updates": prefix_steps, "feed_visits": schedule.size, "schedule_sha256": schedule_hash(schedule),
        "initial_max_abs_logit_difference": initial_difference, "initial_audit_held_feeds": min(16, len(held)),
        "initial_rng_sha256": fingerprint(saved_rng), "optimizer_steps": ending, "training": training,
    }
    write_json(directory / "common.json", receipt)
    return receipt


def continue_production(data, order, prefix_steps, randomized, held, expected, directory, args, inputs, staging, anchor, position, common):
    state = torch.load(directory / "fork-state.pt", map_location="cpu", weights_only=True)
    source = {}
    for width in WIDTHS:
        preserved = torch.load(directory / f"{width}_common/model-P65k.pt", map_location="cpu", weights_only=True)
        source[width] = make_branch(build_model(preserved).to(args.device), width, position, state["optimizers"][width])
    branches, audit = fork_branches(source, state["rng"], args.device)
    if any(p["step"] != prefix_steps for p in audit.values()) or fingerprint(state["rng"]) != common["initial_rng_sha256"]:
        raise ValueError("The restored shared-prefix state does not match its receipt")
    trainer = SynchronizedSteps(args.device, state["scaler"])
    trainer.successful = prefix_steps
    trainer.retries = common["training"]["overflow_retries"]
    frozen_position = position.weight.detach().clone()
    for branch in branches.values():
        branch.model.train()
    visited, continuation = production_steps(
        branches, {name: policy for name, (_, policy) in ARMS.items()}, data,
        {name: index[prefix_steps:] for name, index in order.items()}, trainer, args, "continued_production",
    )
    with np.load(directory / "common-fit-ids.npz", allow_pickle=False) as archive:
        prefix = archive["feed_ids"]
    all_ids = {policy: np.concatenate((prefix, ids)) for policy, ids in visited.items()}
    ending = {name: update_counter(branch.optimizer) for name, branch in branches.items()}
    full = staging["paired_plans"][str(args.seed)]
    common_candidates = common["training"]["candidate_visits"]["common"]
    common_positives = common["training"]["positive_visits"]["common"]
    candidate_visits = {policy: common_candidates + count for policy, count in continuation["candidate_visits"].items()}
    positive_visits = {policy: common_positives + count for policy, count in continuation["positive_visits"].items()}
    hashes = {policy: schedule_hash(ids) for policy, ids in all_ids.items()}
    if (
        set(ending.values()) != {full["steps_per_arm"]}
        or trainer.successful != full["steps_per_arm"]
        or set(candidate_visits.values()) != {full["candidate_exposures_per_arm"]}
        or set(positive_visits.values()) != {full["positive_exposures_per_arm"]}
        or not torch.equal(frozen_position, position.weight)
        or hashes != {"diverse": full["wide_schedule_sha256"], "repeat": full["repeat_schedule_sha256"]}
    ):
        raise ValueError("Effective production training does not match the paired exposure plan")
    produced = score_and_save(
        {name: branch.model for name, branch in branches.items()}, {name: width for name, (width, _) in ARMS.items()},
        "P", 0, randomized, held, expected, directory, args, anchor,
    )
    produced["production-fit-ids.npz"] = atomic_schedule(directory / "production-fit-ids.npz", **all_ids)
    training = {
        "common_prefix_updates": prefix_steps, "continuation_updates": continuation["updates"], "updates": trainer.successful,
        "common_prefix_schedule_sha256": schedule_hash(prefix), "schedule_sha256": hashes, "optimizer_steps": ending,
        "feed_visits": {name: ids.size for name, ids in all_ids.items()},
        "unique_feeds": {name: int(np.unique(ids).size) for name, ids in all_ids.items()},
        "position_frozen": True, "fork_audit": audit, "fork_rng_sha256": common["initial_rng_sha256"],
        "common": common["training"], "continuation": continuation,
        "candidate_visits": candidate_visits, "positive_visits": positive_visits, "overflow_retries": trainer.retries,
    }
    receipt = {
        "state": "completed", "seed": args.seed, "inputs": inputs, "staging": staging, "training": training,
        "files": {**common["files"], "common.json": digest(directory / "common.json"), **produced},
    }
    write_json(directory / "production.json", receipt)
    return receipt


def adapt_randomized(randomized, eligible, held, expected, directory, args, anchor):
    widths = {**COMMON, **{name: width for name, (width, _) in ARMS.items()}}
    checkpoints = {name: directory / name / f"model-{'P65k' if name in COMMON else 'P'}.pt" for name in widths}
    starting_hashes = {name: digest(path) for name, path in checkpoints.items()}
    models = {
        name: build_model(torch.load(path, map_location="cpu", weights_only=True)).to(args.device)
        for name, path in checkpoints.items()
    }
    data = ObservedRandomizedFeeds(randomized)
    trace = train_randomized(models, data, eligible, args.seed, args,
                             lr_multipliers={name: LR_MULTIPLIERS[width] for name, width in widths.items()})
    visits = np.asarray(data.visited).reshape(args.r_epochs, len(eligible))
    expected_feed_ids = np.sort(data.ids[eligible])
    for epoch in visits:
        np.testing.assert_array_equal(np.sort(epoch), expected_feed_ids)
    steps = args.r_epochs * ((len(eligible) + args.batch_size - 1) // args.batch_size)
    if trace["updates"] != steps:
        raise ValueError("Unexpected randomized optimizer budget")
    trace.update(
        fit_feeds=len(eligible), feed_visits=visits.size, schedule_sha256=schedule_hash(visits),
        epoch_schedule_sha256=[schedule_hash(epoch) for epoch in visits],
        optimizer_steps=dict.fromkeys(widths, steps), starting_checkpoint_sha256=starting_hashes,
    )
    files = {"randomized-fit-ids.npz": atomic_schedule(directory / "randomized-fit-ids.npz", feed_ids=visits)}
    files.update(score_and_save(
        {name: models[name] for name in COMMON}, COMMON,
        "R65k", args.r_epochs, randomized, held, expected, directory, args, anchor,
    ))
    files.update(score_and_save(
        {name: models[name] for name in ARMS}, {name: width for name, (width, _) in ARMS.items()},
        "R", args.r_epochs, randomized, held, expected, directory, args, anchor,
    ))
    return trace, files


def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    directory = args.output / f"seed-{args.seed}"
    directory.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    journal_path = directory / "execution.json"
    journal = {"state": "running", "phase": "input_audit", "seed": args.seed, "widths": WIDTHS, "parameters": PARAMETER_COUNTS}
    write_json(journal_path, journal)

    def status(phase):
        journal["phase"] = phase
        write_json(journal_path, journal)

    try:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the configured experiment")
        if args.device == "cuda":
            journal["accelerator"] = torch.cuda.get_device_name(0)
        prior = args.prepared / "priors/item_priors.parquet"
        if digest(prior) != PRIOR_SHA:
            raise ValueError("The randomized prior table must match the original r02")
        anchor, position_state, source_sha, position_sha = load_original(args.r02, args.seed)
        expected, _, _, _, _, references = load_reference(args.prepared / "val", args.r02, args.sid)
        inputs = {
            "source_sha256": source_sha, "position_archive_sha256": position_sha, "prior_sha256": PRIOR_SHA,
            "runner_sha256": digest(__file__), "parts_sha256": digest(args.parts), "reference_sha256": references,
            "exposures": args.exposures, "batch_size": args.batch_size, "r_epochs": args.r_epochs,
            "training_dtype": str(amp_dtype(args.device)), "p_learning_rates": LEARNING_RATES,
            "r_base_learning_rates": LEARNING_RATES, "r_learning_rate_multipliers": LR_MULTIPLIERS,
            "symmetry_break": SYMMETRY_BREAK,
        }
        if complete := finished(directory, "completed", inputs):
            journal.update(state="completed", phase="done", completed_sha256=digest(directory / "completed.json"))
            return complete
        randomized, eligible, held = randomized_data(args.prepared, anchor)
        p_receipt = finished(directory, "production", inputs)
        if p_receipt is None:
            status("production_staging")
            data, plans, staging = stage(
                args.archive, args.prepared, args.work, (args.seed,), args.exposures, args.batch_size,
                feature_names=anchor["feature_names"], normalization=anchor["normalization"],
                part_names=json.loads(args.parts.read_text()),
            )
            staging = json.loads(json.dumps(staging))
            order, prefix_steps = validate_production_plan(data, plans[args.seed], args)
            position = torch.nn.Embedding(len(BOUNDS) + 1, 1).to(args.device)
            position.load_state_dict(position_state, strict=True)
            position.requires_grad_(False)
            common = finished(directory, "common", inputs)
            if common is None:
                status("common_production")
                common = start_common(
                    data, order, prefix_steps, randomized, held, expected, directory, args, inputs, anchor, position,
                )
            status("continued_production")
            p_receipt = continue_production(
                data, order, prefix_steps, randomized, held, expected, directory, args, inputs, staging, anchor, position, common,
            )
            del data
        status("randomized")
        r_training, r_files = adapt_randomized(randomized, eligible, held, expected, directory, args, anchor)
        completed = {
            "state": "completed", "seed": args.seed, "inputs": inputs, "staging": p_receipt["staging"],
            "production": p_receipt["training"], "randomized": r_training,
            "files": {**p_receipt["files"], "production.json": digest(directory / "production.json"), **r_files},
        }
        write_json(directory / "completed.json", completed)
        journal.update(state="completed", phase="done", completed_sha256=digest(directory / "completed.json"))
        return completed
    except Exception as error:
        journal.update(state="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        journal["elapsed_seconds"] = time.monotonic() - started
        write_json(journal_path, journal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "prepared", "r02", "sid", "parts", "work", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--exposures", type=int, default=262_144)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--r-epochs", type=int, default=2)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if min(args.exposures, args.batch_size, args.r_epochs, args.threads) <= 0 or args.exposures % (REPEATS * args.batch_size):
        parser.error("Positive settings required and one complete batch per coverage round")
    run(args)
