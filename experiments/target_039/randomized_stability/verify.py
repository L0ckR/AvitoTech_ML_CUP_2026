"""Exercise both frozen and full continuation paths on genuine randomized CPU feeds."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from compare import digest
from neural_data import FeedData, collate_feeds
from neural_train import FIT_END
from resume import audited_inputs, load_checkpoint
from train_stability import MODES, PARENTS, parameter_hash, predict_eval, train_fixed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("build", "checkpoints", "anchor", "raw", "features", "priors", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    build = json.loads(args.build.read_text())
    root = args.checkpoints / "late-interaction-checkpoints.json"
    _, files = audited_inputs(root, build, args.anchor)
    source = torch.load(args.anchor, weights_only=True, map_location="cpu")
    data = FeedData(
        args.raw, features=args.features, prior_table=args.priors, feature_names=source["feature_names"],
        history_limit=source["model_params"]["history_limit"],
    )
    data.set_normalization(source["normalization"])
    times = data.feeds["timestamp"].to_numpy()
    fit = np.flatnonzero(times <= FIT_END)[:32]
    validation = np.flatnonzero(times > FIT_END)[:3]
    if "position" in collate_feeds([data[int(index)] for index in fit]):
        raise ValueError("CPU probe must run on randomized data without production positions")
    records = {}
    for parent in PARENTS:
        warm = None
        for mode in MODES:
            _, model = load_checkpoint(files[parent][0], source)
            before = {ns: parameter_hash(model, (ns,), True) for ns in ("head.", "interaction.")}
            scores, dropout = {}, []
            hook = model.encoder.layers[0].dropout1.register_forward_hook(
                lambda module, args, value: dropout.append(module.training)
            )

            def capture(epoch):
                frame = predict_eval(model, data, validation, SimpleNamespace(device="cpu", batch_size=32))
                if model.training:
                    raise ValueError("Validation must use eval mode")
                scores[epoch] = frame["score"].to_numpy()

            run = train_fixed(model, data, fit, "cpu", mode, on_score=capture)
            hook.remove()
            if list(scores) != [0, 1, 2] or sum(dropout) < 2 or run["fit_steps_per_epoch"] != 1:
                raise ValueError("Missing CPU epoch, dropout, or update budget")
            if any(parameter_hash(model, (ns,), True) == val for ns, val in before.items()):
                raise ValueError("Readout and interaction must each train")
            if warm is None:
                warm = scores[0]
            else:
                np.testing.assert_array_equal(warm, scores[0])
            records[f"{parent}-{mode}"] = {**run, "train_mode_backbone_dropout_calls": int(sum(dropout)),
                "checkpoint_sha256": digest(files[parent][0]), "scored_epochs": list(scores)}
    for field in ("randomized_order_sha256", "randomized_rng_start", "randomized_rng_end"):
        if len({record[field] for record in records.values()}) != 1:
            raise ValueError(f"Unmatched stream or dropout seed: {field}")
    result = {"state": "verified", "flat_imports": True, "genuine_randomized_no_position": True,
              "paired_exact_epoch_zero_scores": True, "all_arm_streams_and_rng_identical": True,
              "branches": records}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({name: {"trainable": row["trainable_parameters"],
                             "dropout_calls": row["train_mode_backbone_dropout_calls"]}
                      for name, row in records.items()}), flush=True)


if __name__ == "__main__":
    main()
