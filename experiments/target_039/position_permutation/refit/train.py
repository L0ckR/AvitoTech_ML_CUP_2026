"""One matched extra ListNet pass from each of the three final r02 checkpoints."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import polars as pl
import torch

from experiments.neural_fulltrain_20261117.compare import digest, ordinal
from item_priors import priors_from_impressions
from neural_data import FeedData, collate_feeds
from neural_model import HistoryRanker, ranking_loss
from neural_prepare import PRIOR_SOURCE_INDICES
from neural_train import FIT_END


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
TEACHER = ROOT / "solution/history-neural-fulltrain-r02"
FEATURES = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features")
RAW = Path("/tmp/avito-ml-cup-2026/neural-raw/train")
VAL = Path("/tmp/avito-model-plan/real_val")
INVENTORY = Path("/tmp/avito-position-refit/raw-inventory.json")
PRIOR = Path("/tmp/avito-coverage-delta-data/priors/item_priors.parquet")
PRIOR_SUM = "8196fe48d75732ddf907925ce04c15af8fcd2716d2905d8923affb5e7816fee2"
PAIRS_SUM = "dea025843aed825526842b824d6d16c11117470e2c89865510b00e46f737cf6e"
OUT = HERE / "outputs"
SEEDS = (42, 666, 2026)
ARMS = ("selected", "matched")
LR = 1e-5
BATCH = 64


def load_state(seed):
    state = torch.load(TEACHER / f"seed-{seed}/model.pt", weights_only=True, map_location="cpu")
    if state["model_params"]["history_limit"] != 256 or state["model_params"]["width"] != 128:
        raise ValueError("Wrong r02 checkpoint architecture")
    return state


def model_from(state, device):
    model = HistoryRanker(**state["model_params"])
    model.load_state_dict(state["state_dict"], strict=True)
    return model.to(device)


def set_libraries(device):
    torch.set_num_threads(4 if device == "cpu" else 2)
    torch.set_num_interop_threads(1)
    # Score in fp32; mixed precision only inside the model during CUDA training.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def prepare_validation(state):
    data = FeedData(VAL, history_limit=256, features=FEATURES / "val", prior_table=PRIOR,
                    feature_names=state["feature_names"])
    held = np.flatnonzero(data.feeds["timestamp"].to_numpy() > FIT_END)
    if len(held) != 6880 or np.diff(data.offsets)[held].sum() != 662210:
        raise ValueError("Unexpected validation coverage")
    return data, held


def device_batch(examples, device):
    batch = collate_feeds(examples)
    return {k: v.to(device) for k, v in batch.items() if k != "position"}


def save_scores(model, data, held, device, seed, arm, micro, output=OUT):
    model.eval()
    size = np.diff(data.offsets)
    histories = np.diff(data.history_offsets)
    roster = held[np.lexsort((size[held], histories[held] // 32))]
    values, rows = [], []
    with torch.inference_mode():
        for start in range(0, len(roster), micro):
            indices = roster[start:start + micro]
            batch = device_batch([data[int(i)] for i in indices], device)
            values.append(model(batch)[~batch["candidate_padding"]].float().cpu().numpy())
            rows.append(np.concatenate([np.arange(data.offsets[i], data.offsets[i+1]) for i in indices]))
    scored = data.keys[np.concatenate(rows)].with_columns(pl.Series("score", np.concatenate(values))).sort("feed_id", "item_id")
    if len(scored) != 662210 or not scored["score"].is_finite().all():
        raise ValueError("Invalid held prediction")
    keys = scored.select("feed_id", "item_id")
    key_path = output / "keys.parquet"
    if key_path.exists():
        if not pl.read_parquet(key_path).equals(keys):
            raise ValueError("Frozen roster changed")
    else:
        archive = pl.read_parquet(TEACHER / "ensemble-validation.parquet", columns=keys.columns).sort(keys.columns)
        if not keys.equals(archive.cast(keys.schema)):
            raise ValueError("Validation keys differ from original r02")
        keys.write_parquet(key_path, compression="zstd")
    ranks = ordinal(keys["feed_id"], keys["item_id"], scored["score"]).astype(np.uint16)
    path = output / f"{arm}-{seed}.npz"
    with tempfile.NamedTemporaryFile(dir=output, suffix=".tmp", delete=False) as f:
        np.savez_compressed(f, rank=ranks)
    Path(f.name).replace(path)
    return digest(path)


def prepare_training(state, default_priors, pairs, expected_feeds=19223, *,
                     raw_inventory=None, feature_inventory=None):
    inventory = json.loads(INVENTORY.read_text()) if raw_inventory is None else raw_inventory
    feature_paths = (
        {p.name: p for p in (FEATURES / "train").glob("*.parquet")}
        if feature_inventory is None else feature_inventory
    )
    prior_sources = json.loads(Path("/tmp/avito-fulltrain-prior-check/verification.json").read_text())["sources"]
    requested = np.concatenate([pairs["selected_feed_id"].to_numpy(), pairs["control_feed_id"].to_numpy()])
    if len(pairs) != expected_feeds or len(np.unique(requested)) != 2 * expected_feeds:
        raise ValueError("Training inputs overlap")
    shards, lookup = [], {}
    for name, feature_path in sorted(feature_paths.items()):
        shard_number = int(name.split("-")[1])
        wanted = pl.concat([
            pairs.filter(pl.col(f"{arm}_shard") == shard_number)[f"{arm}_feed_id"].alias("feed_id")
            for arm in ("selected", "control")
        ])
        if wanted.is_empty():
            continue
        raw_path = Path(inventory[name])
        raw = pl.scan_parquet(raw_path).filter(pl.col("feed_id").is_in(wanted.implode())).collect()
        numeric = (pl.scan_parquet(feature_path).filter(pl.col("feed_id").is_in(wanted.implode()))
                   .select("feed_id", "item_id", "pos", *[c for c in state["feature_names"] if not c.startswith("item_")])
                   .collect())
        if shard_number in PRIOR_SOURCE_INDICES:
            others = [p for p in prior_sources if int(Path(p).name.split("-")[1]) != shard_number]
            if len(others) != 7:
                raise ValueError("Missing cross-fit prior source")
            prior = priors_from_impressions(pl.scan_parquet(others))
        else:
            prior = default_priors
        # Reuse FeedData's official occurrence alignment and embedding handling on a bounded scratch shard.
        with tempfile.TemporaryDirectory(prefix="r02-subset-") as scratch:
            file = Path(scratch) / name
            raw.write_parquet(file, compression="zstd")
            data = FeedData(RAW, history_limit=256, features=numeric, prior_table=prior,
                            feature_names=state["feature_names"], files=[file])
        del prior, raw, numeric
        if data.feeds["feed_id"].n_unique() != len(data):
            raise ValueError("Duplicated feed")
        shard_idx = len(shards)
        starts = data.offsets[:-1]
        counts = np.add.reduceat(data.targets.numpy(), starts).astype(int)
        for row, (feed, n, y) in enumerate(zip(data.feeds["feed_id"], np.diff(data.offsets), counts, strict=True)):
            if feed in lookup:
                raise ValueError("Duplicated training feed across source shards")
            lookup[feed] = (shard_idx, row, n, y)
        shards.append(data)
        if len(shards) % 8 == 0:
            print(f"loaded training inputs for {len(lookup)} feeds, {len(shards)} shards", flush=True)
    if set(lookup) != set(requested):
        raise ValueError("Raw training coverage mismatch")
    loc = {}
    for arm, prefix in zip(ARMS, ("selected", "control"), strict=True):
        idx = np.array([lookup[i] for i in pairs[f"{prefix}_feed_id"]])
        np.testing.assert_array_equal(idx[:, 2], pairs[f"{prefix}_size"])
        np.testing.assert_array_equal(idx[:, 3], pairs[f"{prefix}_positives"])
        loc[arm] = idx[:, :2]
    return shards, loc


def batch_plan(pairs, seed):
    rng = np.random.default_rng(seed + 417690)
    perm = rng.permutation(len(pairs))
    size = np.maximum(pairs["selected_size"].to_numpy(), pairs["control_size"].to_numpy())
    arranged = perm[np.argsort(size[perm] // 16, kind="stable")]
    chunks = [arranged[i:i + BATCH] for i in range(0, len(pairs), BATCH)]
    return [chunks[i] for i in rng.permutation(len(chunks))]


def fit(model, shards, locations, plan, device, seed, micro, expected_feeds=19223):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01)
    total, visits = 0., 0
    begun = time.monotonic()
    for step, ids in enumerate(plan):
        torch.manual_seed(seed * 100000 + step)
        opt.zero_grad(set_to_none=True)
        batch_loss = torch.zeros((), device=device)
        for off in range(0, len(ids), micro):
            group = ids[off:off + micro]
            batch = device_batch([shards[s][int(i)] for s, i in locations[group]], device)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                pred = model(batch)
                loss = ranking_loss(pred, batch["target"], batch["candidate_padding"], "listnet")
            (loss * (len(group) / len(ids))).backward()
            batch_loss += loss.detach() * len(group)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(grad_norm).item() or not torch.isfinite(batch_loss).item():
            raise FloatingPointError(f"Nonfinite update {step}")
        opt.step()
        total += float(batch_loss)
        visits += len(ids)
        if (step + 1) % 50 == 0:
            print(f"step {step + 1}/{len(plan)}, {visits} feeds, {time.monotonic() - begun:.1f}s", flush=True)
    if visits != expected_feeds or len(plan) != (expected_feeds + BATCH - 1) // BATCH:
        raise ValueError("Incomplete single training pass")
    return {"steps": len(plan), "feeds": visits, "mean_loss": total / visits,
            "elapsed_seconds": time.monotonic() - begun,
            "plan_sha256": hashlib.sha256(np.concatenate(plan).astype("<i4").tobytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--phase", default="all", choices=("start", "train", "all"))
    parser.add_argument("--micro", type=int, default=8)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS, choices=SEEDS)
    parser.add_argument("--weights-dir", type=Path, default=OUT)
    args = parser.parse_args()
    set_libraries(args.device)
    OUT.mkdir(exist_ok=True)
    args.weights_dir.mkdir(parents=True, exist_ok=True)
    if digest(PRIOR) != PRIOR_SUM or digest(HERE / "pairs.parquet") != PAIRS_SUM:
        raise ValueError("Canonical prior or matched roster changed")
    print(f"device {args.device} {torch.cuda.get_device_name() if args.device == 'cuda' else ''}", flush=True)
    initial = load_state(SEEDS[0])
    val, held = prepare_validation(initial)
    if args.phase in ("start", "all"):
        for seed in args.seeds:
            state = load_state(seed)
            val.set_normalization(state["normalization"])
            model = model_from(state, args.device)
            print("step zero", seed, save_scores(model, val, held, args.device, seed, "start", args.micro), flush=True)
            del model
    if args.phase == "start":
        return
    pairs = pl.read_parquet(HERE / "pairs.parquet").sort("selected_feed_id")
    shards, loc = prepare_training(initial, pl.read_parquet(PRIOR), pairs)
    gc.collect()
    for seed in args.seeds:
        state = load_state(seed)
        for data in [val, *shards]:
            data.set_normalization(state["normalization"])
        plan = batch_plan(pairs, seed)
        for arm in ARMS:
            report_path = OUT / f"training-{seed}-{arm}.json"
            if report_path.exists():
                previous = json.loads(report_path.read_text())
                if (previous["rank_sha256"] == digest(OUT / f"{arm}-{seed}.npz")
                        and previous["weight_sha256"] == digest(Path(previous["weights"]))):
                    print("Already completed", seed, arm, flush=True)
                    continue
                raise ValueError("Inconsistent completed training arm")
            model = model_from(state, args.device)
            print("training", arm, seed, flush=True)
            stats = fit(model, shards, loc[arm], plan, args.device, seed, args.micro)
            if torch.equal(model.encoder.layers[0].self_attn.in_proj_weight.detach().cpu(),
                           state["state_dict"]["encoder.layers.0.self_attn.in_proj_weight"]):
                raise ValueError("Encoder weights remained frozen")
            weights = args.weights_dir / f"model-{arm}-{seed}.pt"
            torch.save({**state, "state_dict": {k: v.detach().cpu() for k,v in model.state_dict().items()}}, weights)
            score_hash = save_scores(model, val, held, args.device, seed, arm, args.micro)
            stats.update(seed=seed, arm=arm, device=args.device, history_limit=256, microbatch=args.micro, batch=BATCH,
                         lr=LR, decay=.01, objective="normalized-positive ListNet", weights=str(weights),
                         rank_sha256=score_hash, weight_sha256=digest(weights), matched_feeds_sha256=PAIRS_SUM,
                         baseline_sha256=digest(TEACHER / f"seed-{seed}/model.pt"), official_default_prior=PRIOR_SUM)
            report_path.write_text(json.dumps(stats, indent=2) + "\n")
            print(json.dumps(stats), flush=True)
            del model


if __name__ == "__main__":
    main()
