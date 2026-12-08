"""Double the hidden width of a stock HistoryRanker checkpoint and audit the expansion."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments.neural_fulltrain_20261117.compare import ordinal
from neural_data import FeedData, collate_feeds
from neural_model import HistoryRanker, ranking_loss
from neural_train import FIT_END, predictions

PRIOR_SHA = "8196fe48d75732ddf907925ce04c15af8fcd2716d2905d8923affb5e7816fee2"
ANCHOR_SHA = {
    666: "894455fd3bf6ba44fa7b86ba4db5e68c64e48be8c459b95f45d898977042fdc3",
    42: "3c5cb441049a348033f64ec60b3b4ef0218c25c17290410a43d0e96640a03473",
    2026: "cb9b1c3d4cbeb6010918bc3519e3a9bb36f52bd657c4127c3fa8c1dfa5f878dd",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def double_columns(weight):
    return weight.repeat_interleave(2, dim=1) * 0.5


def grow_checkpoint(checkpoint, symmetry_break=0.0, seed=0):
    """Return a stock ranker with double width and unchanged inference in real arithmetic."""
    if "optimizer" in checkpoint:
        raise ValueError("Pass a model-only checkpoint and initialize the wider optimizer separately")
    params = checkpoint["model_params"]
    with torch.random.fork_rng(devices=[]):
        narrow = HistoryRanker(**params)
        width = narrow.item.out_features
        wide_params = {**params, "width": 2 * width}
        wide = HistoryRanker(**wide_params)
    if any(checkpoint["state_dict"][key].dtype != tensor.dtype for key, tensor in narrow.state_dict().items()):
        raise ValueError("Expansion requires the stock model's parameter dtype")
    narrow.load_state_dict(checkpoint["state_dict"], strict=True)
    source = narrow.state_dict()
    grown = {}

    def widen_linear(name, wide_input):
        weight = source[f"{name}.weight"]
        if wide_input:
            weight = double_columns(weight)
        grown[f"{name}.weight"] = weight.repeat_interleave(2, dim=0)
        grown[f"{name}.bias"] = source[f"{name}.bias"].repeat_interleave(2)

    def widen_norm(name):
        for parameter in ("weight", "bias"):
            key = f"{name}.{parameter}"
            grown[key] = source[key].repeat_interleave(2)

    for name in ("item", "user", "numeric"):
        widen_linear(name, False)
    for name in ("category", "event_type", "event_source", "position"):
        key = f"{name}.weight"
        grown[key] = source[key].repeat_interleave(2, dim=1)
    widen_norm("input_norm")
    widen_norm("encoder.norm")

    for index, block in enumerate(narrow.encoder.layers):
        prefix = f"encoder.layers.{index}"
        heads = block.self_attn.num_heads
        if width % heads:
            raise ValueError("Source width is not divisible into attention heads")
        weight_key = f"{prefix}.self_attn.in_proj_weight"
        bias_key = f"{prefix}.self_attn.in_proj_bias"
        # Adjacent duplication keeps every coordinate within its original head.
        qkv = source[weight_key].reshape(3, width, width)
        factor = qkv.new_tensor([2 ** -0.25, 2 ** -0.25, 1.0])
        weights = qkv.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
        grown[weight_key] = (weights * (0.5 * factor[:, None, None])).reshape(6 * width, 2 * width)
        biases = source[bias_key].reshape(3, width).repeat_interleave(2, dim=1)
        grown[bias_key] = (biases * factor[:, None]).reshape(6 * width)
        for name in ("self_attn.out_proj", "linear1", "linear2"):
            widen_linear(f"{prefix}.{name}", True)
        for name in ("norm1", "norm2"):
            widen_norm(f"{prefix}.{name}")

    first = source["head.0.weight"]
    duplicated, raw = first.split((2 * width, 3 * narrow.embedding_dim + params["feature_count"] + 4), dim=1)
    grown["head.0.weight"] = torch.cat((double_columns(duplicated), raw), dim=1).repeat_interleave(2, dim=0)
    grown["head.0.bias"] = source["head.0.bias"].repeat_interleave(2)
    widen_norm("head.1")
    widen_linear("head.4", True)
    grown["head.6.weight"] = double_columns(source["head.6.weight"])
    grown["head.6.bias"] = source["head.6.bias"].clone()

    if symmetry_break < 0 or not np.isfinite(symmetry_break):
        raise ValueError("Expected a finite nonnegative symmetry-breaking scale")
    if symmetry_break:
        generator = torch.Generator().manual_seed(seed)
        projections = ["head.6.weight"]
        for index in range(len(narrow.encoder.layers)):
            name = f"encoder.layers.{index}.self_attn"
            projections.extend((f"{name}.in_proj_weight", f"{name}.out_proj.weight"))
        for name in projections:
            weight = grown[name]
            amplitude = weight.std(unbiased=False) * symmetry_break
            perturbation = torch.randn(weight.shape[0], weight.shape[1] // 2, dtype=weight.dtype,
                                       generator=generator) * amplitude
            # These columns only consume duplicate input channels at initialization.
            grown[name] = weight + torch.stack((perturbation, -perturbation), dim=-1).flatten(1)

    expected = wide.state_dict()
    if set(source) != set(grown) or set(expected) != set(grown):
        raise ValueError("The expansion must explicitly transform every model tensor")
    for name, tensor in grown.items():
        if tensor.shape != expected[name].shape or tensor.dtype != source[name].dtype:
            raise ValueError(f"Expanded shape or dtype mismatch for {name}")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Nonfinite expanded tensor {name}")
    wide.load_state_dict(grown, strict=True)
    return {**checkpoint, "model_params": wide_params, "state_dict": grown}


def select_feeds(data):
    widths = np.diff(data.offsets)
    histories = np.diff(data.history_offsets)
    later = data.feeds["timestamp"].to_numpy() > FIT_END
    rng = np.random.default_rng(20261119)
    choices = []
    for low, high in ((5, 50), (51, 119), (120, 301)):
        eligible = np.flatnonzero(later & (widths >= low) & (widths <= high) & (histories > 0))
        choices.extend(rng.choice(eligible, 8, replace=False))
    empty = np.flatnonzero(later & (histories == 0))
    choices.extend(rng.choice(empty, min(3, len(empty)), replace=False))
    indexes = np.asarray(sorted(choices))
    early = rng.choice(np.flatnonzero(~later), 8, replace=False)
    if len(np.intersect1d(indexes, early)):
        raise ValueError("Training smoke feeds must be separate from evaluated feeds")
    return indexes, early


def build_model(checkpoint):
    model = HistoryRanker(**checkpoint["model_params"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model


def compare_scores(before, after):
    labels = ("feed_id", "item_id", "target")
    if not before.select(labels).equals(after.select(labels)):
        raise ValueError("Candidate keys or labels changed")
    feed = before["feed_id"].to_numpy()
    item = before["item_id"].to_numpy()
    a = before["score"].to_numpy()
    b = after["score"].to_numpy()
    np.testing.assert_allclose(a, b, atol=2e-5, rtol=1e-5)
    ranks_before, ranks_after = (ordinal(feed, item, score) for score in (a, b))
    np.testing.assert_array_equal(ranks_before, ranks_after)
    return {
        "candidates": len(a), "feeds": len(np.unique(feed)),
        "max_abs_logit_difference": float(abs(a - b).max()),
        "mean_abs_logit_difference": float(abs(a - b).mean()),
        "different_candidate_ranks": int((ranks_before != ranks_after).sum()),
    }


def train_one_step(model, data, indices, seed, symmetry_break):
    names = (
        "head.0.weight", "head.4.bias",
        "encoder.layers.0.self_attn.in_proj_bias",
        "encoder.layers.0.linear1.bias",
    )
    expected = {"head.0.weight", "encoder.layers.0.linear1.bias"}
    if symmetry_break:
        expected.add("head.4.bias")
    torch.manual_seed(seed)
    model.train()
    parameters = dict(model.named_parameters())
    batch = collate_feeds([data[int(i)] for i in indices])
    for key in names:
        if not torch.equal(parameters[key][::2], parameters[key][1::2]):
            raise ValueError(f"Expected exact duplicate outputs before the smoke step in {key}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    loss = ranking_loss(model(batch), batch["target"], batch["candidate_padding"], kind="listnet")
    if not torch.isfinite(loss):
        raise ValueError("Wider model returned a nonfinite ListNet value")
    loss.backward()
    gradient_asymmetry = {}
    for key in names:
        g = parameters[key].grad
        gradient_asymmetry[key] = float((g[::2] - g[1::2]).abs().max())
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    update_asymmetry = {}
    for key in names:
        value = parameters[key].detach()
        delta = (value[::2] - value[1::2]).abs()
        update_asymmetry[key] = {"max_abs_difference": float(delta.max()), "different_entries": int((delta > 1e-6).sum())}
        if key in expected and (gradient_asymmetry[key] < 1e-6 or update_asymmetry[key]["max_abs_difference"] < 1e-6):
            raise ValueError(f"The smoke step did not break duplication in {key}")
    model.eval()
    with torch.inference_mode():
        if not torch.isfinite(model(batch)).all():
            raise ValueError("Nonfinite wider model output after smoke update")
    return {
        "training_feeds": len(indices), "nonpadding_candidates": int((~batch["candidate_padding"]).sum()),
        "listnet": loss.item(), "gradient_norm": float(norm), "optimizer_steps": 1,
        "max_abs_gradient_pair_difference": gradient_asymmetry,
        "after_step_pair_asymmetry": update_asymmetry,
    }


def audit(args):
    root = args.prepared
    prior = root / "priors/item_priors.parquet"
    if digest(prior) != PRIOR_SHA or digest(args.checkpoint) != ANCHOR_SHA[args.seed]:
        raise ValueError("Use the pinned production checkpoint and the canonical prior table")
    source = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (source["epoch"] != 0 or source["model_params"]["width"] != 128
            or source["model_params"]["history_limit"] != 256):
        raise ValueError("Expected a stock 128-wide production checkpoint with full history")
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    wide_state = grow_checkpoint(source, args.symmetry_break, args.seed)
    original, wide = build_model(source), build_model(wide_state)
    data = FeedData(
        root / "val", history_limit=source["model_params"]["history_limit"],
        features=root / "features/val", feature_names=source["feature_names"], prior_table=prior,
    )
    data.set_normalization(source["normalization"])
    check, step = select_feeds(data)
    opts = SimpleNamespace(device="cpu", batch_size=8)
    p0 = predictions(original, data, check, opts)
    p1 = predictions(wide, data, check, opts)
    preservation = compare_scores(p0, p1)
    update = train_one_step(wide, data, step, args.seed, args.symmetry_break)
    result = {
        "source_seed": args.seed, "source_sha256": ANCHOR_SHA[args.seed], "prior_sha256": PRIOR_SHA,
        "relative_antisymmetric_split": args.symmetry_break,
        "model_params": {"before": source["model_params"], "after": wide_state["model_params"]},
        "parameters": {"before": sum(p.numel() for p in original.parameters()),
                       "after": sum(p.numel() for p in wide.parameters())},
        "explicitly_mapped_tensors": len(wide_state["state_dict"]),
        "evaluated_feed_ids": data.feeds[check]["feed_id"].to_list(),
        "evaluated_empty_histories": int((np.diff(data.history_offsets)[check] == 0).sum()),
        "inference": preservation, "dropout_training_update": update,
    }
    if args.wide_checkpoint is not None:
        torch.save(wide_state, args.wide_checkpoint)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=ANCHOR_SHA, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wide-checkpoint", type=Path)
    parser.add_argument("--symmetry-break", type=float, default=0.0)
    audit(parser.parse_args())
