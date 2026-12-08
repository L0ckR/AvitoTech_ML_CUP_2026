"""Measure the latency of full and truncated history on fixed real batches."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.history_attention_scope.measure import (
    CHECKPOINT, FEATURES, FIT_END, SEED, VAL, crop_history, load_data,
)
from neural_data import collate_feeds
from neural_model import HistoryRanker


@torch.inference_mode()
def profile(threads):
    torch.set_num_threads(threads)
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = HistoryRanker(**state["model_params"])
    model.load_state_dict(state["state_dict"])
    model.eval()
    data = load_data(VAL, FEATURES, state)
    lengths = np.diff(data.history_offsets)
    widths = np.diff(data.offsets)
    eligible = np.flatnonzero((data.feeds["timestamp"].to_numpy() > FIT_END) & (lengths > 128))
    selected = np.random.default_rng(SEED).choice(eligible, size=512, replace=False)
    selected = selected[np.lexsort((widths[selected], lengths[selected] // 16))]
    stages = []
    for group in np.split(selected, len(selected) // 16):
        batch = collate_feeds([data[int(i)] for i in group])
        stages.append((batch, crop_history(batch, 128)))
    for batch, cropped in stages[:4]:
        model(batch)
        model(cropped)
    measured = np.empty((3, len(stages), 2), dtype=np.float64)
    for repeat in range(len(measured)):
        for index, batch in enumerate(stages):
            order = (0, 1) if (index + repeat) % 2 == 0 else (1, 0)
            for mode in order:
                started = time.perf_counter()
                scores = model(batch[mode])
                measured[repeat, index, mode] = time.perf_counter() - started
                if not torch.isfinite(scores).all():
                    raise ValueError("Nonfinite latency sample")
    full, short = map(float, measured.sum(axis=(0, 1)))
    return {
        "checkpoint_sha256": digest(CHECKPOINT), "threads": threads, "seed": SEED,
        "held_feeds": len(selected), "batch_size": 16, "repeats": len(measured),
        "mean_history_length": float(lengths[selected].mean()), "mean_candidates": float(widths[selected].mean()),
        "full_seconds_all_repeats": full, "recent128_seconds_all_repeats": short,
        "speedup_forwards_only": full / short,
        "median_paired_batch_speedup": float(np.median(measured[:, :, 0] / measured[:, :, 1])),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    args.output.write_text(json.dumps(profile(args.threads), indent=2, allow_nan=False) + "\n")
