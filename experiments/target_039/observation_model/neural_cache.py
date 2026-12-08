"""Extract matched frozen r02 hidden vectors for the observation-head probe."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from experiments.target_039.frozen_readout.measure import ANCHOR, FEATURES, ROOT, VAL, representations
from experiments.neural_fulltrain_20261117.compare import digest
from neural_data import FeedData
from neural_model import HistoryRanker

SOURCE = Path("/tmp/avito-ml-cup-2026/neural-raw/train")
SOURCE_PARTS = (2, 99, 188, 496)
SOURCE_FEEDS_PER_PART = 768
SEED = 666


class SelectedFeeds:
    def __init__(self, data, indices):
        self.data = data
        self.indices = np.asarray(indices)
        self.offsets = np.r_[0, np.diff(data.offsets)[indices].cumsum()]
        self.history_offsets = np.r_[0, np.diff(data.history_offsets)[indices].cumsum()]
        self.rows = np.concatenate([np.arange(data.offsets[i], data.offsets[i + 1]) for i in indices])
        self.keys = data.keys[self.rows]

    def __getitem__(self, index):
        return self.data[int(self.indices[index])]


def load_data(root, features, anchor, files=None):
    data = FeedData(
        root, features=features, prior_table=ROOT / "solution/item_priors.parquet",
        feature_names=anchor["feature_names"], history_limit=anchor["model_params"]["history_limit"],
        files=files,
    )
    data.set_normalization(anchor["normalization"])
    return data


def extract(data, indices, model, batch, output, holdout=None):
    subset = SelectedFeeds(data, indices)
    raw, hidden, _ = representations(model, subset, batch)
    frame = subset.keys.with_columns(pl.Series("target", data.targets.numpy()[subset.rows].astype(np.int8)),
                                     pl.Series("raw", raw))
    feeds = data.feeds[indices]
    if holdout is not None:
        frame = frame.with_columns(
            pl.Series("pos", data.positions.numpy()[subset.rows]),
            pl.Series("feed_size", np.repeat(np.diff(subset.offsets), np.diff(subset.offsets))),
            pl.lit(holdout).alias("holdout"),
        ).with_columns(pl.col("pos").max().over("feed_id").alias("max_pos"))
    frame = frame.join(feeds, on="feed_id", validate="m:1", maintain_order="left")
    np.save(output.with_suffix(".npy"), hidden, allow_pickle=False)
    frame.write_parquet(output.with_suffix(".parquet"), compression="zstd")
    return {"feeds": len(indices), "candidates": len(frame), "holdout": holdout}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--threads", type=int, default=6)
    cli.add_argument("--batch", type=int, default=16)
    opt = cli.parse_args()
    started = time.monotonic()
    torch.set_num_threads(opt.threads)
    anchor = torch.load(ANCHOR, weights_only=True, map_location="cpu")
    model = HistoryRanker(**anchor["model_params"])
    model.load_state_dict(anchor["state_dict"], strict=True)
    model.eval()
    opt.output.mkdir(parents=True, exist_ok=False)
    source_parts = sorted((SOURCE / "impressions").glob("*.parquet"))
    source_parts = [part for part in source_parts if int(part.name.split("-")[1]) in SOURCE_PARTS]
    if len(source_parts) != len(SOURCE_PARTS):
        raise ValueError("Missing predeclared local production shards")
    report = {}
    rng = np.random.default_rng(SEED)
    for part_index, part in enumerate(source_parts):
        data = load_data(SOURCE, FEATURES.parent / "train" / part.name, anchor, [part])
        chosen = np.sort(rng.choice(len(data), SOURCE_FEEDS_PER_PART, replace=False))
        name = f"production-{part_index}"
        report[name] = extract(data, chosen, model, opt.batch, opt.output / name,
                               holdout=part_index == len(source_parts) - 1)
        report[name]["part"] = part.name
    data = load_data(VAL, FEATURES, anchor)
    report["validation"] = extract(data, np.arange(len(data)), model, opt.batch, opt.output / "validation")
    report.update(anchor_sha256=digest(ANCHOR), extraction_seconds=time.monotonic() - started)
    (opt.output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
