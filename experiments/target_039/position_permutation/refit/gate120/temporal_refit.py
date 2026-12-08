"""Reproduce the incumbent's fixed update budget with both evaluation waves held out."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from experiments.neural_fulltrain_20261117 import compare
from experiments.target_039.position_permutation.refit import train as selected_train
from neural_train import FIT_END, predictions

# The original standalone recipe imports its sibling comparison module by name.
sys.path.append(str(Path(compare.__file__).resolve().parent))
from experiments.target_039.randomized_refit.fit_refit import BATCH, BUDGET, run_updates, tensor_hash


HERE = Path(__file__).resolve().parent
SCRATCH = Path("/mnt/c/Users/doly2/AppData/Local/Temp/avito-position-refit-20261120/temporal-7533")
RAW_HASHES = Path("/tmp/avito-fulltrain/full-randomized-refit-039/build.json")


def make_plan(fit, seed):
    rng = np.random.default_rng(seed)
    passes = (BUDGET + len(fit) - 1) // len(fit)
    return np.concatenate([rng.permutation(fit) for _ in range(passes)])[:BUDGET]


def main():
    device = "cuda"
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    SCRATCH.mkdir(parents=True, exist_ok=True)
    anchors = json.loads(RAW_HASHES.read_text())["anchors"]
    if compare.digest(selected_train.PRIOR) != selected_train.PRIOR_SUM:
        raise ValueError("Unexpected normalization prior for official validation")
    data, held = selected_train.prepare_validation(selected_train.load_state(42))
    times, users = (data.feeds[c].to_numpy() for c in ("timestamp", "user_id"))
    fit = np.flatnonzero((times <= FIT_END) & ((users <= 0) | ~np.isin(users, users[held])))
    if (len(fit), len(held)) != (7533, 6880) or times[fit].max() >= times[held].min():
        raise ValueError("Wrong temporal split")
    ordered = compare.checked_scores(selected_train.TEACHER / "ensemble-validation.parquet", labels=True)
    compare.verify_official_labels(ordered, selected_train.VAL)
    feed, item, labels = (ordered[k].to_numpy() for k in ("feed_id", "item_id", "target"))
    args = SimpleNamespace(device=device, batch_size=8)
    rank_list = []
    receipts = {}
    for seed in (666, 42, 2026):
        anchor = selected_train.TEACHER / f"seed-{seed}/pretrained.pt"
        if compare.digest(anchor) != anchors[str(seed)]:
            raise ValueError("Wrong production checkpoint for time-split incumbent")
        state = torch.load(anchor, map_location="cpu", weights_only=True)
        data.set_normalization(state["normalization"])
        plan = make_plan(fit, seed)
        occurrence_hash = tensor_hash(data.feeds["feed_id"].to_numpy()[plan])
        receipt = SCRATCH / f"fit-{seed}.json"
        target = SCRATCH / f"rank-{seed}.npz"
        if receipt.is_file() and target.is_file():
            record = json.loads(receipt.read_text())
            if record["rank_sha256"] != compare.digest(target) or record["ordered_feed_sha256"] != occurrence_hash or record["source_sha256"] != compare.digest(__file__):
                raise ValueError("Incomplete or stale reference output")
            with np.load(target, allow_pickle=False) as inp:
                rank = inp["rank"]
        else:
            torch.manual_seed(seed)
            model = selected_train.model_from(state, device)
            print(f"Fitting temporal reference seed {seed}", flush=True)
            record = run_updates(model, data, plan, seed, device)
            if record["actual_steps"] != 472 or record["unique_fit_feeds"] != 7533 or record["ordered_feed_sha256"] != occurrence_hash:
                raise ValueError("Training visits differ from the declared temporal reference")
            scored = predictions(model, data, held, args).with_columns(
                pl.col("feed_id", "item_id").cast(pl.Int64), pl.col("target").cast(pl.Int8)).sort("feed_id", "item_id")
            if not ordered.select("feed_id", "item_id", "target").equals(scored.select("feed_id", "item_id", "target")):
                raise ValueError("Temporal reference does not align with frozen official labels")
            rank = compare.ordinal(feed, item, scored["score"].to_numpy()).astype(np.uint16)
            np.savez_compressed(target, rank=rank)
            record.update(rank_sha256=compare.digest(target), source_sha256=compare.digest(__file__),
                          checkpoint=anchors[str(seed)])
            receipt.write_text(json.dumps(record, indent=2) + "\n")
            del model
        rank_list.append(rank)
        receipts[str(seed)] = record
    ensemble = compare.ordinal(feed, item, np.mean(rank_list, axis=0))
    ids, ndcg = compare.per_feed_ndcg(feed, labels, ensemble)
    dest = HERE / "temporal_refit.parquet"
    staging = dest.with_suffix(".partial")
    pl.DataFrame({"feed_id": ids, "temporal_refit": ndcg}).write_parquet(staging, compression="zstd")
    staging.replace(dest)
    summary = {"fit_feeds": len(fit), "held_feeds": len(held), "validation_labels_used_for_updates": 0,
               "latest_fit_timestamp": int(times[fit].max()), "first_held_timestamp": int(times[held].min()),
               "reference": "Same three production anchors, FP32 ListNet, 472 AdamW steps of 32, lr 1e-4 and feed-uniform fresh passes as the public full refit, trained on the earlier 7533 eligible randomized feeds only.",
               "runs": receipts, "per_feed_sha256": compare.digest(dest)}
    (HERE / "temporal_training.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Saved temporal reference", flush=True)


if __name__ == "__main__":
    main()
