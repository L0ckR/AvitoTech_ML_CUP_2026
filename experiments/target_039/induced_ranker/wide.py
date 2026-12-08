"""Stream a fixed 65,536-feed local induced-ranker continuation of the volume study."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import polars as pl
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.target_039.induced_ranker.measure import (
    ABSOLUTE_BOUNDS, ANCHOR, ARMS, BATCH, FEATURES, FIT_END, KEYS, RCT_FEEDS, SEED, SOURCE, VAL,
    InducedRanker, batches_for, collate, digest, evaluate, fit, load_data, loss_for, parameter_hash, scores_for,
)
from neural_data import FeedData

CODE = Path(__file__).resolve().parent
PER_PART, PART_COUNT = 4096, 16
NESTED_ARM = "induced16k"
WIDE_ARM = "induced65k"


def hash_ids(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def hash_normalization(normalization):
    return hashlib.sha256(json.dumps(normalization, sort_keys=True).encode()).hexdigest()


def archive(baseline, volume):
    first = json.loads((baseline / "report.json").read_text())
    larger = json.loads((volume / "report.json").read_text())
    if (
        first["state"] != "completed" or larger["state"] != "completed"
        or larger["baseline_report_sha256"] != digest(baseline / "report.json")
        or not first["trained_from_scratch"] or not larger["trained_from_scratch"]
        or first["initial_parameter_hashes"]["induced"] != larger["initial_parameter_sha256"]
    ):
        raise ValueError("Expected the fixed completed 4k and 16k CPU runs")
    scores = {}
    for folder, run, name in [
        *((baseline, first["prediction_sha256"][arm], arm) for arm in ARMS),
        (volume, larger["prediction_sha256"], NESTED_ARM),
    ]:
        path = folder / f"{name}-validation.parquet"
        if digest(path) != run:
            raise ValueError(f"Archived predictions changed for {name}")
        scores[name] = pl.read_parquet(path).sort(KEYS)
    return first, larger, scores


def prepare_sources(protocol, larger):
    parts = sorted((SOURCE / "impressions").glob("*.parquet"))
    if [int(source.name.split("-")[1]) for source in parts] != protocol["production_parts"]:
        raise ValueError("The fixed sixteen official source shards must be present")
    ids_by_part = {}
    nested = set()
    for path in parts:
        available = pl.read_parquet(path, columns=["feed_id"])
        if available["feed_id"].n_unique() != len(available) or not (FEATURES.parent / "train" / path.name).is_file():
            raise ValueError(f"Incomplete source {path.name}")
        selected = available.sort(pl.col("feed_id").hash(seed=SEED), "feed_id")["feed_id"].head(PER_PART)
        if len(selected) != PER_PART:
            raise ValueError(f"Source shard has too few official feeds: {path.name}")
        ids_by_part[path] = set(selected)
        if path.name in larger["production_shards"]:
            nested.update(ids_by_part[path])
    union = set.union(*ids_by_part.values())
    if len(union) != 65536 or len(nested) != 16384:
        raise ValueError("Expected 65,536 distinct source feeds and all 16,384 nested IDs")
    if hash_ids(sorted(nested)) != larger["nested_production_ids_sha256"]["fit16384"]:
        raise ValueError("Previous 16k sample is not an exact subset of the expanded fit")
    order = np.random.default_rng(SEED).permutation(PART_COUNT)
    return [(parts[i], ids_by_part[parts[i]]) for i in order], {
        "fit16384": hash_ids(sorted(nested)), "fit65536": hash_ids(sorted(union)),
    }


def train_production(model, parts, config, normalization, random_start):
    model.train()
    bias = nn.Embedding(len(ABSOLUTE_BOUNDS)+1, 1)
    nn.init.zeros_(bias.weight)
    optimizer = torch.optim.AdamW([
        {"params": model.parameters(), "lr": 0.0005}, {"params": bias.parameters(), "lr": 0.01},
    ], weight_decay=0.01)
    parameters = [value for group in optimizer.param_groups for value in group["params"]]
    applied = 0

    def count_step(*_):
        nonlocal applied
        applied += 1

    hook = optimizer.register_step_post_hook(count_step)
    start = time.monotonic()
    prior = pl.read_parquet(ROOT / "solution/item_priors.parquet")
    observations, losses, timings, shards = [], [], [], []
    try:
        for source, selected in parts:
            opened = time.monotonic()
            data = FeedData(
                SOURCE, files=[source], features=FEATURES.parent / "train" / source.name,
                prior_table=prior, feature_names=config["feature_names"],
                history_limit=config["model_params"]["history_limit"],
            )
            if data.positions is None or data.targets is None or int(data.feeds["timestamp"].max()) >= random_start:
                raise ValueError(f"Source fails position/label/time contract in {source.name}")
            data.set_normalization(normalization)
            all_ids = data.feeds["feed_id"].to_numpy()
            indices = np.flatnonzero(np.isin(all_ids, list(selected)))
            if len(indices) != PER_PART or set(all_ids[indices]) != selected:
                raise ValueError(f"Loaded shard does not match deterministic membership of {source.name}")
            part_number = int(source.name.split("-")[1])
            schedule = batches_for(data, indices, SEED + part_number)
            data_elapsed = time.monotonic()-opened
            first_step = applied
            for batch_ids in schedule:
                if len(batch_ids) != BATCH:
                    raise ValueError("Expanded fit must use full stock batches")
                batch = collate(data, batch_ids)
                before = time.perf_counter()
                torch.manual_seed(SEED+applied+1)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_for(model, batch, bias)
                if not torch.isfinite(loss):
                    raise ValueError(f"Nonfinite loss after {applied} updates")
                loss.backward()
                nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                optimizer.step()
                timings.append(time.perf_counter()-before)
                losses.append(float(loss.detach()))
                observations.extend(all_ids[batch_ids].tolist())
            if applied-first_step != PER_PART//BATCH:
                raise ValueError(f"Skipped an optimizer step in {source.name}")
            shard = {
                "part": source.name, "feed_count": len(indices), "steps": applied-first_step,
                "actual_total_steps": applied, "data_wall_s": data_elapsed, "wall_s": time.monotonic()-opened,
                "median_optimizer_step_s": float(np.median(timings[-PER_PART//BATCH:])),
                "last_block_listnet": float(np.mean(losses[-PER_PART//BATCH:])),
            }
            shards.append(shard)
            print(json.dumps({"phase":"production", **shard}), flush=True)
            del data
    finally:
        hook.remove()
    if (len(observations), len(set(observations)), applied) != (65536, 65536, 2048):
        raise ValueError("Actual optimizer work and observed source population differ from the protocol")
    return {
        "unique_feeds": len(set(observations)), "observed_feeds": len(observations), "actual_optimizer_steps": applied,
        "feed_order_sha256": hash_ids(observations), "membership_sha256": hash_ids(sorted(observations)),
        "optimizer_wall_s": float(np.sum(timings)), "median_step_seconds": float(np.median(timings)),
        "mean_listnet": float(np.mean(losses)), "shards": shards, "elapsed_s": time.monotonic()-start,
    }


def run(args):
    started = time.monotonic()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    first, larger, reference = archive(args.primary_from, args.wide_from)
    protocol = json.loads((CODE / "wide-protocol.json").read_text())
    parts, membership = prepare_sources(protocol, larger)
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = torch.load(ANCHOR, map_location="cpu", weights_only=True)
    config = {key:checkpoint[key] for key in ("model_params","feature_names","normalization")}
    del checkpoint
    val = load_data(VAL, FEATURES, config)
    timestamps = val.feeds["timestamp"].to_numpy()
    earlier, held = np.flatnonzero(timestamps <= FIT_END), np.flatnonzero(timestamps > FIT_END)
    if (len(earlier), len(held)) != (7543,6880) or val.positions is not None:
        raise ValueError("Expected the same official randomized source keys")
    randomized = np.random.default_rng(SEED).choice(earlier, RCT_FEEDS, replace=False)
    normalization = val.fit_normalization(randomized)
    normalization_sha = hash_normalization(normalization)
    random_plan = batches_for(val, randomized, SEED+1)
    order_sha = hash_ids(val.feeds["feed_id"].to_numpy()[np.concatenate(random_plan)])
    if (
        normalization_sha != larger["normalization_sha256"]
        or order_sha != first["training"]["randomized"]["feed_order_sha256"]
        or order_sha != larger["training"]["randomized"]["feed_order_sha256"]
    ):
        raise ValueError("Randomized normalization or fit order differs before training")
    torch.manual_seed(SEED)
    model = InducedRanker(**config["model_params"])
    before = parameter_hash(model)
    if before != larger["initial_parameter_sha256"]:
        raise ValueError("Expanded fit initialization differs")
    print(json.dumps({"phase":"preflight_complete","unique_production":65536,"unique_randomized":RCT_FEEDS,
                      "nested":membership,"elapsed_s":time.monotonic()-started}),flush=True)
    production = train_production(model, parts, config, normalization, int(timestamps.min()))
    if production["membership_sha256"] != membership["fit65536"]:
        raise ValueError("Loaded source differs from the checked production population")
    models = {WIDE_ARM:model}
    randomized_trace = fit(models,val,random_plan,"randomized")
    if randomized_trace["feed_order_sha256"] != order_sha or randomized_trace["actual_optimizer_steps"] != 64:
        raise ValueError("Final randomized updates do not match the exact intended budget")
    prediction, forward_elapsed = scores_for(models,val,held,args.output)
    summary, per_feed = evaluate(val,reference | prediction)
    per_feed.write_parquet(args.output/"per-feed.parquet", compression="zstd")
    result = {
        "state": "completed", "cpu_threads": args.threads, "protocol_sha256": digest(CODE/"wide-protocol.json"),
        "initial_parameter_sha256":before, "final_parameter_sha256":parameter_hash(model),
        "normalization_sha256":normalization_sha, "nested_production_ids_sha256":membership,
        "16000_reference_sha256":digest(args.wide_from/"report.json"),
        "4000_reference_sha256":digest(args.primary_from/"report.json"),
        "fixed_randomized_order_matches_both":True,"parameters":sum(p.numel() for p in model.parameters()),
        "training":{"production":production,"randomized":randomized_trace},
        "validation_forward_elapsed_s":forward_elapsed, "validation":summary,
        "prediction_sha256":digest(args.output/f"{WIDE_ARM}-validation.parquet"), "elapsed_s":time.monotonic()-started,
    }
    (args.output/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"state":result["state"],"scores":{k:x["ndcg"] for k,x in summary.items()},
                      "elapsed_s":result["elapsed_s"]}),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("primary-from","wide-from","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--threads",type=int,choices=range(1,8),default=7)
    run(parser.parse_args())
