"""Append two trainable identity blocks to a production HistoryRanker checkpoint."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = next(
    path for path in (HERE, *HERE.parents) if (path / "neural_model.py").is_file()
)
sys.path.insert(0, str(ROOT))
from neural_data import FeedData, collate_feeds
from neural_model import HistoryRanker, ranking_loss

SOURCE = ROOT / "solution/history-neural-fulltrain-r02/seed-666/pretrained.pt"
VAL = Path("/tmp/avito-model-plan/real_val")
FEATURES = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features/val")
PRIORS = ROOT / "solution/item_priors.parquet"
EXIT_WEIGHTS = ("self_attn.out_proj.weight", "linear2.weight")
INNER_WEIGHTS = ("self_attn.in_proj_weight", "linear1.weight")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_model(checkpoint):
    model = HistoryRanker(**checkpoint["model_params"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model


def grow(checkpoint, seed=666):
    """Append pre-norm blocks with zero-initialized residual exits."""
    config = dict(checkpoint["model_params"])
    if config["layers"] != 2 or checkpoint["epoch"] != 0:
        raise ValueError("Need a two-layer r02 before randomized fitting")
    config["layers"] = 4
    old = checkpoint["state_dict"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = HistoryRanker(**config)
    grown = model.state_dict()
    added = {
        name
        for name in grown
        if name.startswith(("encoder.layers.2.", "encoder.layers.3."))
    }
    if set(grown) != set(old) | added or set(old) & added:
        raise ValueError("Unexpected new HistoryRanker parameters")
    model.load_state_dict({**grown, **old}, strict=True)
    for block in model.encoder.layers[2:]:
        if not block.norm_first:
            raise ValueError("Identity initialization requires pre-norm")
        for exit_layer in (block.self_attn.out_proj, block.linear2):
            nn.init.zeros_(exit_layer.weight)
            nn.init.zeros_(exit_layer.bias)
    return {**checkpoint, "state_dict": model.state_dict(), "model_params": config}


def real_batch(config, checkpoint, raw, features, priors):
    data = FeedData(
        raw,
        features=features,
        prior_table=priors,
        history_limit=config["history_limit"],
        feature_names=checkpoint["feature_names"],
    )
    data.set_normalization(checkpoint["normalization"])
    candidates = np.diff(data.offsets)
    history = np.diff(data.history_offsets)
    eligible = np.flatnonzero((candidates >= 20) & (candidates <= 150))
    if len(eligible) < 8:
        raise ValueError(
            "Need at least eight real evaluation feeds with 20 to 150 candidates"
        )
    by_history = eligible[np.argsort(history[eligible], kind="stable")]
    indices = by_history[np.linspace(0, len(eligible) - 1, 8, dtype=int)]
    batch = collate_feeds([data[i] for i in indices])
    if (
        int(batch["target"].sum()) == 0
        or (~batch["candidate_padding"] & (batch["target"] == 0)).sum() == 0
    ):
        raise ValueError("Need positive and negative candidates")
    return batch, data.feeds[indices]["feed_id"].to_list()


def last_blocks_gradients(model, names):
    gradients = {}
    for index in (2, 3):
        parameters = dict(model.encoder.layers[index].named_parameters())
        for name in names:
            parameter = parameters[name]
            gradient = parameter.grad
            if (
                not parameter.requires_grad
                or gradient is None
                or not torch.isfinite(gradient).all()
            ):
                raise ValueError(f"Invalid gradient for new block {index}.{name}")
            gradients[f"{index}.{name}"] = float(gradient.norm())
    return gradients


def validate(before, after, raw, features, priors):
    old_model, new_model = make_model(before).eval(), make_model(after).eval()
    old_state, new_state = old_model.state_dict(), new_model.state_dict()
    for key, tensor in old_state.items():
        if not torch.equal(tensor, new_state[key]):
            raise ValueError(f"Original parameter changed at initialization: {key}")
    batch, feed_ids = real_batch(before["model_params"], before, raw, features, priors)
    with torch.inference_mode():
        old_scores, new_scores = old_model(batch), new_model(batch)
    torch.testing.assert_close(old_scores, new_scores, atol=1e-6, rtol=0)
    valid = ~batch["candidate_padding"]
    if not torch.equal(
        old_scores.masked_fill(~valid, -torch.inf).argsort(
            dim=-1, descending=True, stable=True
        ),
        new_scores.masked_fill(~valid, -torch.inf).argsort(
            dim=-1, descending=True, stable=True
        ),
    ):
        raise ValueError("Growing changed the exact eval ranks")
    optimizer = torch.optim.AdamW(new_model.parameters(), lr=0.0001, weight_decay=0)
    scores = new_model(batch)
    initial_loss = ranking_loss(
        scores, batch["target"], batch["candidate_padding"], kind="listnet"
    )
    initial_loss.backward()
    exits = last_blocks_gradients(new_model, EXIT_WEIGHTS)
    if any(norm == 0 for norm in exits.values()):
        raise ValueError("A new residual exit lacks a first-step gradient")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    updated_scores = new_model(batch)
    updated_loss = ranking_loss(
        updated_scores, batch["target"], batch["candidate_padding"], kind="listnet"
    )
    updated_loss.backward()
    inner = last_blocks_gradients(new_model, INNER_WEIGHTS)
    if any(norm == 0 for norm in inner.values()):
        raise ValueError(
            "A new block's inner weights do not learn after updating its exit"
        )
    return {
        "real_feed_ids": feed_ids,
        "candidate_rows": int(valid.sum()),
        "history_sizes": (~batch["history_padding"]).sum(dim=1).tolist(),
        "max_eval_logit_delta": float((old_scores - new_scores).abs().max()),
        "candidate_ranks_equal": True,
        "first_step_exit_gradient_norm": exits,
        "second_step_inner_gradient_norm": inner,
        "listnet_initial": float(initial_loss.detach()),
        "listnet_after_step": float(updated_loss.detach()),
        "original_parameters": sum(p.numel() for p in old_model.parameters()),
        "grown_parameters": sum(p.numel() for p in new_model.parameters()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw", type=Path, default=VAL)
    parser.add_argument("--features", type=Path, default=FEATURES)
    parser.add_argument("--priors", type=Path, default=PRIORS)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    target = args.output.resolve()
    if target == args.input.resolve() or target.exists():
        raise ValueError("Use a new checkpoint output path")
    torch.set_num_threads(args.threads)
    source = torch.load(args.input, map_location="cpu", weights_only=True)
    update = grow(source, seed=args.seed)
    results = validate(source, update, args.raw, args.features, args.priors)
    update["depth_growth"] = {
        "anchor_sha256": digest(args.input),
        "seed": args.seed,
        "from_layers": 2,
        "to_layers": 4,
        "zero_initialized_exits": list(EXIT_WEIGHTS),
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as directory:
        staging = Path(directory) / target.name
        torch.save(update, staging)
        verification = torch.load(staging, map_location="cpu", weights_only=True)
        make_model(verification)
        results.update(
            checkpoint_sha256=digest(staging),
            source_sha256=update["depth_growth"]["anchor_sha256"],
            growth_seed=args.seed,
        )
        report = staging.with_suffix(".verification.json")
        report.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        staging.replace(target)
        report.replace(target.with_suffix(".verification.json"))
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
