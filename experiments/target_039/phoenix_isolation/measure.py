"""Teach r02 with the candidate-to-candidate isolation used by Phoenix."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.candidate_attention.measure import mask_other_candidates
from experiments.target_039.candidate_context_block.measure import HISTORY_LIMIT
from experiments.target_039.terminal_mask.measure import (
    ABSOLUTE_BOUNDS, ANCHOR, FEATURES, SEED, VAL, batches_for, evaluate,
    fit, load_data, load_production, score,
)
from neural_data import collate_feeds
from neural_model import HistoryRanker
from neural_train import FIT_END


def isolate(model):
    return model.encoder.register_forward_pre_hook(mask_other_candidates, with_kwargs=True)


def initialize(anchor, initialization):
    torch.manual_seed(SEED)
    model = HistoryRanker(**anchor["model_params"])
    if initialization == "checkpoint":
        model.load_state_dict(anchor["state_dict"])
    return model


@torch.inference_mode()
def check_isolation(anchor, initialization, randomized, selected):
    model = initialize(anchor, initialization)
    model.eval()
    batch = collate_feeds([randomized[int(i)] for i in selected])
    single = {name: value[:, :1] if name.startswith("candidate_") else value for name, value in batch.items()}
    shared_first = model(batch)[:, :1]
    with isolate(model):
        expected = model(single)
        isolated = model(batch)[:, :1]
    torch.testing.assert_close(isolated, expected, rtol=0, atol=5e-6)
    return {"tested_feeds": len(selected),
            "max_isolated_batch_vs_single": float((isolated - expected).abs().max()),
            "max_full_attention_vs_isolated": float((shared_first - isolated).abs().max())}


def run(args):
    torch.set_num_threads(args.threads)
    started = time.monotonic()
    anchor = torch.load(ANCHOR, map_location="cpu", weights_only=True)
    position = json.loads(ANCHOR.with_name("run.json").read_text())["pretraining"]
    if (anchor["epoch"] != 0 or anchor["model_params"]["history_limit"] != 256
            or position["position_upper_bounds"] != list(ABSOLUTE_BOUNDS)):
        raise ValueError("Expected the original production r02 checkpoint")
    anchor["model_params"]["history_limit"] = HISTORY_LIMIT
    anchor["state_dict"]["position.weight"] = anchor["state_dict"]["position.weight"][:HISTORY_LIMIT]
    pos = torch.tensor(position["position_bias"])
    with TemporaryDirectory(prefix="avito-phoenix-isolation-") as scratch:
        production, sources = load_production(anchor, Path(scratch), args.feeds_per_part)
    randomized = load_data(VAL, FEATURES, anchor)
    times = randomized.feeds["timestamp"].to_numpy()
    earlier = np.flatnonzero(times <= FIT_END)
    held = np.flatnonzero(times > FIT_END)
    if (len(earlier), len(held)) != (7543, 6880) or production.feeds["timestamp"].max() >= times.min():
        raise ValueError("Unexpected official sample chronology")
    users = randomized.feeds["user_id"].to_numpy()
    eligible = earlier[(users[earlier] <= 0) | ~np.isin(users[earlier], users[held])]
    sampled = np.random.default_rng(SEED).choice(eligible, size=args.randomized_feeds, replace=False)
    preflight = check_isolation(anchor, args.initialization, randomized, sampled[:args.batch_size])
    print(json.dumps({"isolation_preflight": preflight}), flush=True)
    production_batches = batches_for(production, np.arange(len(production)), args.batch_size, SEED)
    randomized_batches = batches_for(randomized, sampled, args.batch_size, SEED + 1)
    training, predictions = {}, {}
    for arm in ("standard", "isolation_trained"):
        model = initialize(anchor, args.initialization)
        encoder = "encoder.layers.0.self_attn.in_proj_weight"
        initial = model.state_dict()[encoder].clone()
        with isolate(model) if arm == "isolation_trained" else nullcontext():
            production_result = fit(model, production, production_batches, None, pos, stage=0)
            print(json.dumps({"arm": arm, "stage": "production", **production_result}), flush=True)
            randomized_result = fit(model, randomized, randomized_batches, None, None, stage=1)
            print(json.dumps({"arm": arm, "stage": "randomized", **randomized_result}), flush=True)
            training[arm] = {"production": production_result, "randomized": randomized_result}
            predictions[arm] = score(model, randomized, held, args.batch_size)
        if torch.equal(model.state_dict()[encoder], initial):
            raise ValueError("The encoder did not update")
        if arm == "standard":
            with isolate(model):
                predictions["isolation_inference_only"] = score(model, randomized, held, args.batch_size)
    contrast = (
        ("isolation_trained", "standard"), ("isolation_inference_only", "standard"),
        ("isolation_trained", "isolation_inference_only"), ("isolation_trained", "r02"),
        ("preserve_sid_isolation_trained", "preserve_sid_standard"),
        ("preserve_sid_isolation_trained", "preserve_sid_isolation_inference_only"),
        ("preserve_sid_isolation_trained", "sid"), ("preserve_sid_standard", "sid"),
    )
    return {"history_limit": HISTORY_LIMIT, "seed": SEED, "checkpoint_sha256": digest(ANCHOR),
            "initialization": args.initialization,
            "production_shards": sources, "production_feeds": len(production), "randomized_feeds": len(sampled),
            "batch_size": args.batch_size, "parameters_per_arm": sum(p.numel() for p in model.parameters()),
            "training": training, "isolation_preflight": preflight,
            "splits": evaluate(randomized, predictions, contrast), "elapsed_seconds": time.monotonic() - started}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feeds-per-part", type=int, default=1024)
    parser.add_argument("--randomized-feeds", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--initialization", choices=("checkpoint", "fresh"), default="checkpoint")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n")
