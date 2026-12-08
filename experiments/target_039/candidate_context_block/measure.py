"""Compare learned candidate-to-candidate attention with a parameter-matched MLP."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.terminal_mask.measure import (
    ABSOLUTE_BOUNDS, ANCHOR, FEATURES, SEED, VAL, batches_for, evaluate,
    fit, load_data, load_production, score,
)
from neural_data import collate_feeds
from neural_model import HistoryRanker
from neural_train import FIT_END

HISTORY_LIMIT = 128
ARMS = ("attention", "tokenwise")


class CandidateRanker(HistoryRanker):
    def __init__(self, mode, **parameters):
        super().__init__(**parameters)
        width = self.item.out_features
        self.candidate_mode = mode
        self.candidate_norm = nn.LayerNorm(width)
        if mode == "attention":
            self.candidate_block = nn.MultiheadAttention(width, 4, batch_first=True)
            last = self.candidate_block.out_proj
        elif mode == "tokenwise":
            self.candidate_block = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
            last = self.candidate_block[-1]
        else:
            raise ValueError(f"Unknown added block: {mode}")
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def _candidate_context(self, contextual, padding):
        values = self.candidate_norm(contextual)
        if self.candidate_mode == "attention":
            update, _ = self.candidate_block(values, values, values, key_padding_mask=padding, need_weights=False)
        else:
            update = self.candidate_block(values)
        return contextual + update.masked_fill(padding[:, :, None], 0)


def from_anchor(anchor, arm):
    torch.manual_seed(SEED)
    model = CandidateRanker(arm, **anchor["model_params"])
    missing, unexpected = model.load_state_dict(anchor["state_dict"], strict=False)
    expected = {name for name in model.state_dict() if name.startswith(("candidate_block.", "candidate_norm."))}
    if set(missing) != expected or unexpected:
        raise ValueError("Loading must restore exactly the original truncated r02 weights")
    return model


@torch.inference_mode()
def check_initialization(anchor, data, selected):
    base = HistoryRanker(**anchor["model_params"])
    base.load_state_dict(anchor["state_dict"])
    base.eval()
    batch = collate_feeds([data[int(index)] for index in selected])
    scores = base(batch)
    sizes = {}
    for arm in ARMS:
        model = from_anchor(anchor, arm).eval()
        torch.testing.assert_close(model(batch), scores, atol=0, rtol=0)
        sizes[arm] = sum(parameter.numel() for parameter in model.parameters())
    if abs(sizes["attention"] - sizes["tokenwise"]) != base.item.out_features:
        raise ValueError("Unexpected difference in model sizes")
    return sizes, int((~batch["candidate_padding"]).sum())


def run(args):
    torch.set_num_threads(args.threads)
    started = time.monotonic()
    anchor = torch.load(ANCHOR, map_location="cpu", weights_only=True)
    position = json.loads(ANCHOR.with_name("run.json").read_text())["pretraining"]
    if (anchor["epoch"] != 0 or anchor["model_params"]["history_limit"] != 256
            or position["position_upper_bounds"] != list(ABSOLUTE_BOUNDS)):
        raise ValueError("Expected original stage-zero r02 and its position correction")
    anchor["model_params"]["history_limit"] = HISTORY_LIMIT
    anchor["state_dict"]["position.weight"] = anchor["state_dict"]["position.weight"][:HISTORY_LIMIT]
    bias = torch.tensor(position["position_bias"])
    with TemporaryDirectory(prefix="avito-candidate-block-") as scratch:
        production, sources = load_production(anchor, Path(scratch), args.feeds_per_part)
    randomized = load_data(VAL, FEATURES, anchor)
    times = randomized.feeds["timestamp"].to_numpy()
    earlier = np.flatnonzero(times <= FIT_END)
    held = np.flatnonzero(times > FIT_END)
    if (len(earlier), len(held)) != (7543, 6880) or production.feeds["timestamp"].max() >= times.min():
        raise ValueError("Expected unchanged chronology for production and randomized labels")
    users = randomized.feeds["user_id"].to_numpy()
    eligible = earlier[(users[earlier] <= 0) | ~np.isin(users[earlier], users[held])]
    sampled = np.random.default_rng(SEED).choice(eligible, size=args.randomized_feeds, replace=False)
    sizes, parity_rows = check_initialization(anchor, randomized, sampled[:args.batch_size])
    print(json.dumps({"parameters": sizes, "exact_initial_candidate_scores": parity_rows,
                      "production_feeds": len(production), "randomized_feeds": len(sampled)}), flush=True)
    p_plan = batches_for(production, np.arange(len(production)), args.batch_size, SEED)
    r_plan = batches_for(randomized, sampled, args.batch_size, SEED + 1)
    training, predictions = {}, {}
    for arm in ARMS:
        model = from_anchor(anchor, arm)
        measured = time.monotonic()
        initial = fit(model, production, p_plan, None, bias, stage=0)
        initial["elapsed_seconds"] = time.monotonic() - measured
        print(json.dumps({"arm": arm, "stage": "production", **initial}), flush=True)
        measured = time.monotonic()
        adapted = fit(model, randomized, r_plan, None, None, stage=1)
        adapted["elapsed_seconds"] = time.monotonic() - measured
        encoder = "encoder.layers.0.self_attn.in_proj_weight"
        if torch.equal(model.state_dict()[encoder], anchor["state_dict"][encoder]):
            raise ValueError("The original encoder did not update")
        training[arm] = {"production": initial, "randomized": adapted}
        print(json.dumps({"arm": arm, "stage": "randomized", **adapted}), flush=True)
        predictions[arm] = score(model, randomized, held, args.batch_size)
    contrasts = (
        ("attention", "tokenwise"), ("attention", "r02"), ("tokenwise", "r02"),
        ("blend_attention", "blend_tokenwise"),
        ("preserve_sid_attention", "preserve_sid_tokenwise"),
        ("preserve_sid_attention", "sid"), ("preserve_sid_tokenwise", "sid"),
    )
    return {
        "checkpoint_sha256": digest(ANCHOR), "seed": SEED, "history_limit": HISTORY_LIMIT,
        "production_shards": sources, "production_feeds": len(production), "randomized_feeds": len(sampled),
        "earlier_randomized_feeds_removed_shared_users": len(earlier) - len(eligible),
        "batch_size": args.batch_size, "model_parameters": sizes, "exact_initial_candidate_scores": parity_rows,
        "training": training, "splits": evaluate(randomized, predictions, contrasts),
        "elapsed_seconds": time.monotonic() - started,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feeds-per-part", type=int, default=1024)
    parser.add_argument("--randomized-feeds", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n")
