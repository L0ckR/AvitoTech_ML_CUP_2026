"""Test matched production selection with all parameters of the r02 ranker trainable."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import polars as pl
import torch

from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.matched_production_domains.measure import load_production
from experiments.target_039.terminal_mask.measure import (
    ABSOLUTE_BOUNDS, ANCHOR, FEATURES, SEED, VAL, batches_for, evaluate,
    fit, load_data, score,
)
from experiments.target_039.weak_position_coupling.selection import production_summaries, select_feeds
from neural_model import HistoryRanker
from neural_train import FIT_END

INVENTORY = Path("/tmp/avito-hindsight-expanded-039/inventory.json")
HISTORY = 128
SIZE = 6144
BATCH = 32
ARMS = ("weak", "strong")


def run(threads):
    started = time.monotonic()
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    records = json.loads(INVENTORY.read_text())
    if len(records) != 62:
        raise ValueError("Expected the reviewed 62-shard raw production manifest")
    paths = [Path(record["path"]) for _, record in sorted(records.items())]
    raw_r = pl.scan_parquet(sorted((VAL / "impressions").glob("*.parquet")))
    excluded = raw_r.filter(pl.col("user_id") > 0).select(pl.col("user_id").unique()).collect()["user_id"].implode()
    summary = production_summaries(paths, raw=True)
    chosen, _, sample = select_feeds(summary, excluded, cap=SIZE)
    print(json.dumps({"sample": sample}), flush=True)
    pair_keys = np.column_stack([chosen[arm] for arm in ARMS])
    anchor = torch.load(ANCHOR, map_location="cpu", weights_only=True)
    exposure = json.loads(ANCHOR.with_name("run.json").read_text())["pretraining"]
    if anchor["epoch"] != 0 or exposure["position_upper_bounds"] != list(ABSOLUTE_BOUNDS):
        raise ValueError("Wrong starting checkpoint or shape of exposure offsets")
    anchor["model_params"]["history_limit"] = HISTORY
    anchor["state_dict"]["position.weight"] = anchor["state_dict"]["position.weight"][:HISTORY]
    with TemporaryDirectory(prefix="avito-weak-position-039-") as scratch:
        production, pairs = load_production(anchor, paths, pair_keys, Path(scratch))
    randomized = load_data(VAL, FEATURES, anchor)
    times = randomized.feeds["timestamp"].to_numpy()
    fit_index, held = np.flatnonzero(times <= FIT_END), np.flatnonzero(times > FIT_END)
    users = randomized.feeds["user_id"].to_numpy()
    keep = (users[fit_index] <= 0) | ~np.isin(users[fit_index], users[held])
    eligible = fit_index[keep]
    if (len(eligible), len(held)) != (7533, 6880) or production.feeds["timestamp"].max() >= times.min():
        raise ValueError("Unexpected dataset chronology or evaluated split size")
    other = dict(zip(pairs[:, 0], pairs[:, 1], strict=True))
    weak = batches_for(production, pairs[:, 0], BATCH, SEED)
    strong = [np.asarray([other[key] for key in group]) for group in weak]
    r_plan = batches_for(randomized, eligible, BATCH, SEED + 1)
    positions = torch.tensor(exposure["position_bias"])
    predictions, training = {}, {}
    for arm, p_plan in zip(ARMS, (weak, strong), strict=True):
        torch.manual_seed(SEED)
        model = HistoryRanker(**anchor["model_params"])
        model.load_state_dict(anchor["state_dict"])
        p_fit = fit(model, production, p_plan, None, positions, stage=0)
        print(json.dumps({"arm": arm, "stage": "production", **p_fit}), flush=True)
        r_fit = fit(model, randomized, r_plan, None, None, stage=1)
        print(json.dumps({"arm": arm, "stage": "randomized", **r_fit}), flush=True)
        if torch.equal(model.encoder.layers[0].self_attn.in_proj_weight,
                       anchor["state_dict"]["encoder.layers.0.self_attn.in_proj_weight"]):
            raise ValueError("Expected the original encoder to update")
        training[arm] = {"production": p_fit, "randomized": r_fit}
        predictions[arm] = score(model, randomized, held, BATCH)
    contrasts = (("weak", "strong"), ("weak", "r02"),
                 ("preserve_sid_weak", "preserve_sid_strong"), ("preserve_sid_weak", "sid"),
                 ("preserve_sid_strong", "sid"))
    return {"source_shards": {key: rec["crc32"] for key, rec in sorted(records.items())},
            "checkpoint_sha256": digest(ANCHOR), "history_limit": HISTORY, "randomized_fit_feeds": len(eligible),
            "production": sample, "training": training, "validation": evaluate(randomized, predictions, contrasts),
            "elapsed_seconds": time.monotonic() - started}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.threads), indent=2, allow_nan=False) + "\n")
