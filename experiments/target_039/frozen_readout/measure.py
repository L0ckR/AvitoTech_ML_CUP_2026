"""Probe learned candidate representations before any randomized-label tuning."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.special import ndtri

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.retrieval.measure import (
    FIT_END, KEYS, R02, TUNE_END, VAL, fit_logit, load_scores, ordinal,
    paired_statistics, per_feed_ndcg,
)
from neural_data import FeedData, collate_feeds
from neural_model import HistoryRanker

ANCHOR = ROOT / "solution/history-neural-fulltrain-r02/seed-666/pretrained.pt"
FEATURES = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features/val")


@torch.inference_mode()
def representations(model, data, batch_size):
    lengths = np.diff(data.history_offsets)
    sizes = np.diff(data.offsets)
    order = np.lexsort((sizes, lengths // 16))
    hidden = np.empty((len(data.keys), model.head[-1].in_features), dtype=np.float32)
    context = np.empty((len(data.keys), model.item.out_features), dtype=np.float32)
    raw = np.empty(len(data.keys), dtype=np.float32)
    observed = {}

    def capture_head(_, inputs):
        observed["head"] = inputs[0]

    def capture_context(_, _args, output):
        observed["context"] = output

    hooks = (model.head[-1].register_forward_pre_hook(capture_head), model.encoder.register_forward_hook(capture_context))
    try:
        for start in range(0, len(order), batch_size):
            selected = order[start:start + batch_size]
            batch = collate_feeds([data[int(index)] for index in selected])
            rows = np.concatenate([np.arange(data.offsets[i], data.offsets[i + 1]) for i in selected])
            logits = model(batch)
            mask = ~batch["candidate_padding"]
            prefix = batch["history_padding"].shape[1] + 1
            raw[rows] = logits[mask].numpy()
            hidden[rows] = observed["head"][mask].numpy()
            context[rows] = observed["context"][:, prefix:][mask].numpy()
            if start % (batch_size * 120) == 0:
                print(json.dumps({"encoded_feeds": int(start + len(selected)), "all_feeds": len(order)}), flush=True)
    finally:
        for hook in hooks:
            hook.remove()
    if not all(np.isfinite(value).all() for value in (raw, hidden, context)):
        raise ValueError("Frozen neural embeddings must be finite")
    return raw, hidden, context


def ranked(rows, is_fit):
    feed, item = (rows[key].to_numpy() for key in KEYS)
    starts = np.r_[0, np.flatnonzero(np.diff(feed)) + 1]
    counts = np.diff(np.r_[starts, len(feed)])
    scores = load_scores(rows, is_fit)
    mean = np.mean([ordinal(feed, item, raw) for raw in scores.T], axis=0, dtype=np.float64)
    original = ordinal(feed, item, mean)
    return starts, counts, mean, original


def fit_and_compare(meta, rows, arrays):
    cut = np.isin(rows["feed_id"], meta.filter(pl.col("timestamp") <= FIT_END)["feed_id"])
    fit_rows, held_rows = rows.filter(cut), rows.filter(~cut)
    starts, counts, _, anchor = ranked(fit_rows, True)
    starts_v, counts_v, mean, r02 = ranked(held_rows, False)
    target = fit_rows["target"].to_numpy()
    archive = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(KEYS)
    if not archive.select(*KEYS, "target").equals(held_rows.select(*KEYS, "target")):
        raise ValueError("Held-out rows do not match the r02 archive")
    np.testing.assert_array_equal(r02, archive["score"])

    metadata = meta.filter(pl.col("timestamp") > FIT_END).sort("feed_id")
    feed, item, labels = (held_rows[name].to_numpy() for name in (*KEYS, "target"))
    users = metadata["user_id"].to_numpy()
    np.testing.assert_array_equal(feed[starts_v], metadata["feed_id"])
    cluster = np.where(users > 0, users, -feed[starts_v].astype(np.int64) - 1)
    tuning = metadata["timestamp"].to_numpy() <= TUNE_END
    x = np.column_stack((ndtri((anchor - 0.5) / np.repeat(counts, counts)).astype(np.float32), *(a[cut] for a in arrays)))
    v = np.column_stack((ndtri((r02 - 0.5) / np.repeat(counts_v, counts_v)).astype(np.float32), *(a[~cut] for a in arrays)))
    center, std = x.mean(0, dtype=np.float64).astype(np.float32), x.std(0, dtype=np.float64).astype(np.float32).clip(min=1e-5)
    for matrix in (x, v):
        matrix -= center
        matrix /= std
        np.clip(matrix, -10, 10, out=matrix)

    widths = np.cumsum([1, *(1 if array.ndim == 1 else array.shape[1] for array in arrays)])
    values = {"r02": per_feed_ndcg(feed, labels, r02)[1]}
    coefficients = {}
    for name, count in zip(("numeric", "head", "context"), widths[2:]):
        # Contiguous BLAS matrices avoid copies during each optimization step.
        train_x = np.ascontiguousarray(x[:, :count], dtype=np.float64)
        fitted = fit_logit(train_x, starts, counts, target)
        coefficients[name] = {"input_features": int(count), "norm": float(np.linalg.norm(fitted))}
        direct = ordinal(feed, item, v[:, :count] @ fitted)
        blended = ordinal(feed, item, mean * 0.75 + direct * 0.25)
        values[f"{name}_direct"] = per_feed_ndcg(feed, labels, direct)[1]
        values[f"{name}_blend25"] = per_feed_ndcg(feed, labels, blended)[1]
        print(json.dumps({"fitted": name, "input_features": int(count)}), flush=True)

    report = {}
    contrasts = [(name, "r02") for name in values if name != "r02"]
    contrasts.extend((f"{name}_blend25", "numeric_blend25") for name in ("head", "context"))
    for split, mask in (("tuning", tuning), ("late", ~tuning)):
        report[split] = {
            "ndcg": {name: float(values[name][mask].mean()) for name in values},
            "comparisons": {f"{a}_vs_{b}": paired_statistics((values[a] - values[b])[mask], cluster[mask]) for a, b in contrasts},
        }
    return {"fit_feeds": len(starts), "fit_rows": len(fit_rows), "coefficients": coefficients, "splits": report}


def run(output, batch_size, threads):
    torch.set_num_threads(threads)
    started = time.monotonic()
    anchor = torch.load(ANCHOR, weights_only=True, map_location="cpu")
    if anchor["epoch"] != 0:
        raise ValueError("Expected the pre-randomization r02 checkpoint")
    model = HistoryRanker(**anchor["model_params"])
    model.load_state_dict(anchor["state_dict"], strict=True)
    model.eval()
    data = FeedData(VAL, features=FEATURES, prior_table=ROOT / "solution/item_priors.parquet",
                    feature_names=anchor["feature_names"], history_limit=model.history_limit)
    data.set_normalization(anchor["normalization"])
    raw, hidden, context = representations(model, data, batch_size)
    index = data.keys.with_row_index("order").sort(KEYS)["order"].to_numpy()
    rows = data.keys.with_columns(pl.Series("target", data.targets.numpy().astype(np.int8)))[index]
    arrays = [raw[index], data.features.numpy()[index], hidden[index], context[index]]
    metadata = data.feeds
    del data, raw, hidden, context
    result = fit_and_compare(metadata, rows, arrays)
    result.update(anchor_sha256=digest(ANCHOR), runtime_s=time.monotonic() - started)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--batch-size", type=int, default=16)
    cli.add_argument("--threads", type=int, default=6)
    args = cli.parse_args()
    run(args.output, args.batch_size, args.threads)
