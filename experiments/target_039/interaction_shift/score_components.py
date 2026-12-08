"""Score the audited matched epoch-zero production checkpoints on CPU."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments/target_039/late_interaction")]
from model import from_checkpoint
from neural_data import FeedData, collate_feeds
from neural_model import HistoryRanker
from neural_train import FIT_END, TUNE_END

VAL = Path("/tmp/avito-model-plan/real_val")
FEATURES = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features/val")
CHECKPOINTS = Path("/tmp/avito-fulltrain/late-interaction-resume-data")
ARMS = ("broad", "conditional")


@torch.inference_mode()
def score(data, model, order, batch_size):
    backbone, component = (
        np.full(len(data.keys), np.nan, dtype=np.float32) for _ in range(2)
    )
    start_time = time.monotonic()
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        batch = collate_feeds([data[int(index)] for index in indices])
        valid = ~batch["candidate_padding"]
        rows = np.concatenate(
            [np.arange(data.offsets[i], data.offsets[i + 1]) for i in indices]
        )
        xb = HistoryRanker.forward(model, batch)[valid].numpy()
        xi = model.interaction(batch)[valid].numpy()
        if not np.isfinite(xb).all() or not np.isfinite(xi).all():
            raise FloatingPointError("Nonfinite component score")
        backbone[rows] = xb
        component[rows] = xi
        if start % (batch_size * 48) == 0:
            print(
                json.dumps(
                    {
                        "scored_feeds": min(start + batch_size, len(order)),
                        "seconds": time.monotonic() - start_time,
                    }
                ),
                flush=True,
            )
    return backbone, component


def run(output, batch_size, threads):
    anchor = torch.load(
        ROOT / "solution/history-neural-fulltrain-r02/seed-666/pretrained.pt",
        weights_only=True,
        map_location="cpu",
    )
    metadata = json.loads(
        (CHECKPOINTS / "late-interaction-checkpoints.json").read_text()
    )
    models = {}
    for arm in ARMS:
        record = metadata["arms"][arm]
        path = CHECKPOINTS / record["checkpoint_file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["checkpoint_sha256"]:
            raise ValueError(f"Unexpected hash on {arm} checkpoint")
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state["epoch"] != 0 or state["late_interaction_history"] != 64:
            raise ValueError(
                f"{arm} checkpoint is not the matched pre-adaptation checkpoint"
            )
        if any(
            state[name] != anchor[name]
            for name in ("model_params", "feature_names", "normalization")
        ):
            raise ValueError(f"{arm} checkpoint disagrees with input layout")
        models[arm] = from_checkpoint(state, recompute=False).eval()
    torch.set_num_threads(threads)
    data = FeedData(
        VAL,
        history_limit=anchor["model_params"]["history_limit"],
        features=FEATURES,
        feature_names=anchor["feature_names"],
        prior_table=ROOT / "solution/item_priors.parquet",
    )
    data.set_normalization(anchor["normalization"])
    times = data.feeds["timestamp"].to_numpy()
    selected = np.flatnonzero(times > FIT_END)
    if len(selected) != 6880:
        raise ValueError("Unexpected evaluation feed universe")
    history = np.diff(data.history_offsets)[selected]
    candidates = np.diff(data.offsets)[selected]
    order = selected[np.lexsort((candidates, history // 16))]

    values = {}
    for arm, model in models.items():
        print(json.dumps({"arm": arm, "stage": "scoring_cpu_fp32"}), flush=True)
        values[f"{arm}_backbone"], values[f"{arm}_interaction"] = score(
            data, model, order, batch_size
        )
    scored = np.isfinite(values["broad_backbone"])
    included = np.repeat(times > FIT_END, np.diff(data.offsets))
    np.testing.assert_array_equal(scored, included)
    candidate_time = np.repeat(times, np.diff(data.offsets))
    predictions = (
        data.keys.with_columns(
            pl.Series("target", data.targets.numpy().astype(np.int8)),
            pl.Series("tuning", candidate_time <= TUNE_END),
            *(pl.Series(name, scores) for name, scores in values.items()),
        )
        .filter(pl.Series(scored))
        .sort("feed_id", "item_id")
    )
    if predictions.height != 662210 or predictions["feed_id"].n_unique() != 6880:
        raise ValueError("Unexpected candidate coverage")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".partial")
    predictions.write_parquet(temporary, compression="zstd")
    temporary.replace(output)
    print(
        json.dumps({"predictions": str(output), "candidates": predictions.height}),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    run(args.output, args.batch, args.threads)
