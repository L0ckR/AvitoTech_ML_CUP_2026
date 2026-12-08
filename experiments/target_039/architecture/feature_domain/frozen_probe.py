"""Probe absolute numeric inputs of a frozen r02 ranker."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments/neural_fulltrain_20261117")]
from compare import (
    SEEDS,
    checked_scores,
    digest,
    ordinal,
    paired_bootstrap,
    per_feed_ndcg,
)
from neural_data import FeedData, collate_feeds
from neural_model import HistoryRanker
from neural_train import FIT_END, TUNE_END

VAL = Path("/tmp/avito-model-plan/real_val")
FEATURES = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features/val")
ARCHIVED = Path("/tmp/avito-fulltrain/results/train-r02")
CHECKPOINT = ROOT / "solution/history-neural-fulltrain-r02/seed-666/model.pt"
ABSOLUTE = tuple(f"f{i}" for i in range(1, 6))
MODES = ("clean", "global_mean", "centered")


def center_values(data, selected_columns):
    values = data.features[:, selected_columns].numpy().astype(np.float64)
    counts = np.diff(data.offsets)
    if np.any(counts < 1):
        raise ValueError("Need nonempty feeds to center absolute values")
    mean = np.add.reduceat(values, data.offsets[:-1], axis=0) / counts[:, None]
    offset = np.repeat(mean, counts, axis=0)
    scale = data.normalization[1].numpy()[selected_columns]
    return torch.tensor(
        np.clip((values - offset) / scale, -10, 10), dtype=torch.float32
    )


@torch.inference_mode()
def measure_logits(data, model, indices, batch_size, columns, centered):
    lengths = np.diff(data.history_offsets)[indices]
    candidates = np.diff(data.offsets)[indices]
    indices = indices[np.lexsort((candidates, lengths // 16))]
    scores = {name: np.full(len(data.keys), np.nan, dtype=np.float32) for name in MODES}
    started = time.monotonic()
    for start in range(0, len(indices), batch_size):
        chosen = indices[start : start + batch_size]
        batch = collate_feeds([data[i] for i in chosen])
        rows = np.concatenate(
            [np.arange(data.offsets[i], data.offsets[i + 1]) for i in chosen]
        )
        valid = ~batch["candidate_padding"]
        original = batch["candidate_features"]
        for mode in MODES:
            features = original.clone()
            if mode == "global_mean":
                features[..., columns] = 0
            if mode == "centered":
                for field, col in enumerate(columns):
                    features[..., col][valid] = centered[rows, field]
            logits = model({**batch, "candidate_features": features})[valid].numpy()
            if not np.isfinite(logits).all():
                raise FloatingPointError(f"Nonfinite {mode} logits")
            scores[mode][rows] = logits
        if start % (batch_size * 48) == 0:
            print(
                f"Scored {min(start + batch_size, len(indices))}/{len(indices)} feeds in {time.monotonic() - started:.1f}s",
                flush=True,
            )
    completed = np.isfinite(scores["clean"])
    return (
        data.keys.with_columns(
            pl.Series("target", data.targets.numpy().astype(np.int8)),
            *(pl.Series(key, values) for key, values in scores.items()),
        )
        .filter(pl.Series(completed))
        .sort("feed_id", "item_id")
    )


def assess(frame, metadata):
    feed, item, target = (
        frame[col].to_numpy() for col in ("feed_id", "item_id", "target")
    )
    baseline = checked_scores(ARCHIVED / "ensemble-validation.parquet", labels=True)
    baseline = baseline.join(
        metadata.select(pl.col("feed_id").cast(pl.Int64)), on="feed_id", how="semi"
    )
    frame_key_labels = frame.select(
        pl.col("feed_id", "item_id").cast(pl.Int64), "target"
    )
    if not frame_key_labels.equals(baseline.select("feed_id", "item_id", "target")):
        raise ValueError(
            "Frozen predictions do not cover official candidate keys and labels"
        )
    old_logits = []
    for seed in SEEDS:
        key_frame = checked_scores(
            ARCHIVED / f"seed-{seed}/validation_predictions.parquet", labels=True
        )
        key_frame = key_frame.join(
            metadata.select(pl.col("feed_id").cast(pl.Int64)), on="feed_id", how="semi"
        )
        if not key_frame.select("feed_id", "item_id", "target", "tuning").equals(
            baseline.select("feed_id", "item_id", "target", "tuning")
        ):
            raise ValueError(
                f"Archival candidate ordering or labels differ for seed {seed}"
            )
        old_logits.append(key_frame["score"].to_numpy())
    archived_ranks = [ordinal(feed, item, values) for values in old_logits]
    rank_sum = np.sum(archived_ranks, axis=0)
    if not np.array_equal(ordinal(feed, item, rank_sum), baseline["score"].to_numpy()):
        raise ValueError("Could not reconstruct the exact r02 ensemble")
    ranks = {name: ordinal(feed, item, frame[name].to_numpy()) for name in MODES}
    metric = {
        "r02": per_feed_ndcg(feed, target, baseline["score"].to_numpy())[1],
        "archived_seed_666": per_feed_ndcg(feed, target, archived_ranks[0])[1],
    }
    for key, order in ranks.items():
        metric[f"single_{key}"] = per_feed_ndcg(feed, target, order)[1]
        metric[f"blend_{key}"] = per_feed_ndcg(
            feed, target, ordinal(feed, item, rank_sum + order)
        )[1]
    keys, start, counts = np.unique(feed, return_index=True, return_counts=True)
    np.testing.assert_array_equal(keys, metadata["feed_id"].to_numpy())
    top = archived_ranks[0] == np.repeat(counts, counts)
    clean_delta = np.abs(old_logits[0] - frame["clean"].to_numpy())
    parity = {
        "max_logit_difference": float(clean_delta.max()),
        "mean_logit_difference": float(clean_delta.mean()),
        "candidate_rank_agreement": float(np.mean(ranks["clean"] == archived_ranks[0])),
        "top1_agreement": float(np.mean(archived_ranks[0][top] == ranks["clean"][top])),
    }
    if parity["candidate_rank_agreement"] < 0.995 or parity["top1_agreement"] < 0.999:
        raise ValueError(
            f"Clean frozen scoring cannot reproduce archived ranks: {parity}"
        )
    user = metadata["user_id"].to_numpy()
    cluster = np.where(user > 0, user, -1 - keys.astype(np.int64))
    tuning = baseline["tuning"].to_numpy()[start]
    np.testing.assert_array_equal(tuning, metadata["timestamp"].to_numpy() <= TUNE_END)
    by_slice = {}
    for split, select in (("tuning", tuning), ("late", ~tuning)):
        comparisons = {}
        for key in MODES[1:]:
            for estimator, controls in (
                ("single", ("single_clean",)),
                ("blend", ("blend_clean", "r02")),
            ):
                name = f"{estimator}_{key}"
                for control in controls:
                    delta = metric[name] - metric[control]
                    comparisons[f"{name}_vs_{control}"] = paired_bootstrap(
                        delta[select], cluster[select]
                    )
        by_slice[split] = {
            "feeds": int(select.sum()),
            "ndcg": {
                key: float(values[select].mean()) for key, values in metric.items()
            },
            "comparisons": comparisons,
        }
    return {"clean_parity": parity, "slices": by_slice}


def run(args):
    torch.set_num_threads(args.threads)
    started = time.monotonic()
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = HistoryRanker(**checkpoint["model_params"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    data = FeedData(
        VAL,
        features=FEATURES,
        prior_table=ROOT / "solution/item_priors.parquet",
        feature_names=checkpoint["feature_names"],
        history_limit=model.history_limit,
    )
    data.set_normalization(checkpoint["normalization"])
    columns = [data.feature_names.index(name) for name in ABSOLUTE]
    indices = np.flatnonzero(data.feeds["timestamp"].to_numpy() > FIT_END)
    if len(indices) != 6880:
        raise ValueError("Expected both complete validation slices")
    centered = center_values(data, columns)
    metadata = data.feeds[indices].sort("feed_id")
    frame = measure_logits(data, model, indices, args.batch, columns, centered)
    result = assess(frame, metadata)
    result.update(
        seed=666,
        checkpoint_epoch=checkpoint["epoch"],
        checkpoint_sha256=digest(CHECKPOINT),
        candidate_rows=frame.height,
        modified_features=ABSOLUTE,
        runtime_s=time.monotonic() - started,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--output", type=Path, default=HERE / "frozen-results.json")
    args = parser.parse_args()
    results = run(args)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(json.dumps(results), flush=True)
