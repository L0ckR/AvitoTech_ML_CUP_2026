"""Provide unbiased frozen predictions for the history-interaction pilot."""

import argparse
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from neural_data import FeedData
from neural_model import HistoryRanker
from neural_train import predictions

VALIDATION = Path("/tmp/avito-model-plan/real_val")
FEATURES = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features/val")
PRIOR = ROOT / "solution/item_priors.parquet"
R02 = ROOT / "solution/history-neural-fulltrain-r02"
CHECKPOINT = R02 / "seed-666/pretrained.pt"


def load_val():
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if checkpoint["epoch"] != 0:
        raise ValueError(
            "Need a production-only checkpoint without randomized validation training"
        )
    data = FeedData(
        VALIDATION,
        history_limit=checkpoint["model_params"]["history_limit"],
        features=FEATURES,
        feature_names=checkpoint["feature_names"],
        prior_table=PRIOR,
    )
    data.set_normalization(checkpoint["normalization"])
    return data, checkpoint


def cache_path(directory):
    checkpoint_digest = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    return directory / f"production-scores-{checkpoint_digest[:12]}.parquet"


def teacher_scores(data, checkpoint, directory, batch_size, device):
    path = cache_path(directory)
    if not path.is_file():
        model = HistoryRanker(**checkpoint["model_params"]).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        indices = np.lexsort(
            (np.diff(data.offsets), np.diff(data.history_offsets) // 16)
        )
        frame = predictions(
            model, data, indices, SimpleNamespace(batch_size=batch_size, device=device)
        )
        directory.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        frame.write_parquet(partial, compression="zstd")
        partial.replace(path)
    cached = pl.read_parquet(path)
    rows = data.keys.join(
        cached, on=["feed_id", "item_id"], validate="1:1", maintain_order="left"
    )
    if (
        rows.height != data.keys.height
        or not np.array_equal(rows["target"].to_numpy(), data.targets.numpy())
        or not np.isfinite(rows["score"].to_numpy()).all()
    ):
        raise ValueError("Teacher predictions do not cover validation candidates")
    return torch.tensor(rows["score"].to_numpy(), dtype=torch.float32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    dataset, state = load_val()
    print(
        f"Scoring all {len(dataset)} feeds with the production-only teacher", flush=True
    )
    teacher_scores(dataset, state, args.cache, args.batch, args.device)
    print(cache_path(args.cache), flush=True)
