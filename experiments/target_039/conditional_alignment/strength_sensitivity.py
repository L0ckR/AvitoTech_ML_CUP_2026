"""Replay the locked conditional-alignment runner with one weaker coefficient."""

import argparse
import inspect
import json
from pathlib import Path

import torch

from experiments.target_039.conditional_alignment import measure


def weaker_fit(protocol):
    # Preserve the primary runner byte-for-byte. Substitute precisely one term
    # of its pinned training function for this exploratory replay.
    source = inspect.getsource(measure.fit_students)
    before = "objective = losses.mean() + penalty"
    if source.count(before) != 1:
        raise ValueError("Expected one alignment term in the original loss")
    coefficient = float(protocol["alignment_coefficient"])
    source = source.replace(before, f"objective = losses.mean() + {coefficient!r} * penalty")
    functions = dict(vars(measure))
    exec(compile(source, __file__, "exec"), functions)
    return functions["fit_students"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=measure.CACHE)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    here = Path(__file__).parent
    protocol_path = here / "sensitivity-protocol.json"
    protocol = json.loads(protocol_path.read_text())
    if (measure.digest(here / "protocol.json") != protocol["primary_protocol_sha256"]
            or measure.digest(here / "measure.py") != protocol["primary_runner_sha256"]):
        raise ValueError("The primary experiment is no longer the pinned version")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    data, reference, inputs = measure.load_data(args.cache)
    fit = weaker_fit(protocol)
    reports, predictions = {}, {}
    for seed in measure.SEEDS:
        students, reports[seed] = fit(data, seed)
        predictions[seed] = measure.infer(students, data)
    value = {
        "protocol_sha256": measure.digest(protocol_path), "code_sha256": measure.digest(__file__),
        "primary_runner_sha256": protocol["primary_runner_sha256"],
        "alignment_coefficient": protocol["alignment_coefficient"], "inputs": inputs,
        "training": reports, "validation": measure.evaluate(predictions, data, reference),
    }
    args.output.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
