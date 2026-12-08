"""Compare masking selected production labels with an equally sized matched mask."""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.neural_fulltrain_20261117.compare import digest, ordinal, paired_bootstrap, per_feed_ndcg
from experiments.target_039.observation_model.neural_cache import SOURCE, SOURCE_PARTS, load_data
from experiments.target_039.frozen_readout.measure import ANCHOR, FEATURES, VAL
from neural_data import collate_feeds
from neural_model import HistoryRanker, ranking_loss
from neural_train import FIT_END, TUNE_END

SEED = 666
ABSOLUTE_BOUNDS = (0, 2, 4, 9, 19, 39, 79, 159)
WIDTH_BOUNDS = (10, 20, 35, 50, 80, 120, 199)
SID = ROOT / "solution/sid-next-item-20261118/per_feed.parquet"
R02 = ANCHOR.parent.parent / "ensemble-validation.parquet"
ARMS = ("terminal", "matched", "unmasked")


def load_production(anchor, scratch, feeds_per_part):
    sources = [p for p in sorted((SOURCE / "impressions").glob("*.parquet"))
               if int(p.name.split("-")[1]) in SOURCE_PARTS]
    if len(sources) != len(SOURCE_PARTS):
        raise ValueError("Missing fixed production shards")
    raw_paths, numeric = [], []
    for source in sources:
        selected = pl.read_parquet(source).sort(pl.col("feed_id").hash(seed=SEED), "feed_id").head(feeds_per_part)
        if len(selected) != feeds_per_part:
            raise ValueError(f"Shard too small for fixed sample {source.name}")
        raw = scratch / source.name
        selected.write_parquet(raw)
        raw_paths.append(raw)
        numeric.append(pl.read_parquet(FEATURES.parent / "train" / source.name).join(
            selected.select("feed_id"), on="feed_id", how="semi"
        ))
    return load_data(SOURCE, pl.concat(numeric), anchor, raw_paths), [p.name for p in sources]


def masks_for(data):
    sizes = np.diff(data.offsets)
    start = data.offsets[:-1]
    candidate_feed = np.repeat(np.arange(len(data)), sizes)
    y = data.targets.numpy() > 0
    pos = data.positions.numpy()
    categories = data.category.numpy()
    maximal = np.maximum.reduceat(pos, start)
    positives = np.add.reduceat(y.astype(np.int32), start)
    candidate_max = maximal[candidate_feed]
    target_slot = candidate_max - np.where(candidate_max < 30, 2, 0)
    is_terminal = y & (pos == target_slot)
    if np.add.reduceat(is_terminal.astype(np.int32), start).max() > 1:
        raise ValueError("Terminal position is repeated in a feed")

    rng = np.random.default_rng(SEED)
    terminal = rng.permutation(np.flatnonzero(is_terminal))
    terminal_feeds = np.unique(candidate_feed[terminal])
    other = rng.permutation(np.flatnonzero(y & ~np.isin(candidate_feed, terminal_feeds)))
    absolute = np.searchsorted(ABSOLUTE_BOUNDS, pos)
    width = np.searchsorted(WIDTH_BOUNDS, sizes)
    strata = defaultdict(list)

    def stratum(index):
        feed = candidate_feed[index]
        return (categories[index], positives[feed], maximal[feed] < 30, width[feed], absolute[index])

    for index in other:
        strata[stratum(index)].append(index)
    matched_treatment, matched_control, used = [], [], set()
    for index in terminal:
        available = [r for r in strata[stratum(index)] if candidate_feed[r] not in used]
        if available:
            ref = min(available, key=lambda r: abs(pos[r] - pos[index]))
            matched_treatment.append(index)
            matched_control.append(ref)
            used.add(candidate_feed[ref])
    if not matched_treatment:
        raise ValueError("No matched terminal positives in the fixed sample")
    masks = {arm: np.zeros(len(y), dtype=bool) for arm in ARMS}
    masks["terminal"][matched_treatment] = True
    masks["matched"][matched_control] = True
    target, control = map(np.asarray, (matched_treatment, matched_control))
    if (not y[np.r_[target, control]].all()
            or not is_terminal[target].all() or is_terminal[control].any()
            or set(candidate_feed[target]) & set(candidate_feed[control])
            or any(stratum(t) != stratum(c) for t, c in zip(target, control))):
        raise ValueError("Invalid matched masks")
    report = {
        "observed_positive_candidates": int(y.sum()),
        "terminal_positive_candidates": int(is_terminal.sum()),
        "masked_positive_candidates_per_arm": len(target),
        "masked_feeds_losing_the_only_positive_per_arm": int((positives[candidate_feed[target]] == 1).sum()),
        "paired_median_position_distance": float(np.median(np.abs(pos[target] - pos[control]))),
        "matched_strata": ["category", "positive_count", "max_pos_lt_30", "size_band", "absolute_position_band"],
        "production_candidates": len(y),
        "type": "Mask in loss only, preserve all candidates in attention.",
    }
    return masks, report


def batches_for(data, indices, batch_size, seed):
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(indices)
    # Use similarly sized slates in a batch and replay the exact plan in every arm.
    lengths = np.diff(data.offsets)[shuffled]
    arranged = shuffled[np.argsort(lengths // 32, kind="stable")]
    chunks = list(np.split(arranged, np.arange(batch_size, len(arranged), batch_size)))
    return [chunks[j] for j in rng.permutation(len(chunks))]


def fit(model, data, plan, mask, position_bias, stage):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.01)
    absolute = torch.tensor(ABSOLUTE_BOUNDS) if position_bias is not None else None
    losses, used_feeds = [], 0
    model.train()
    for step, indices in enumerate(plan):
        examples = [data[int(i)] for i in indices]
        if mask is not None:
            for example, i in zip(examples, indices):
                example["loss_mask"] = torch.from_numpy(mask[data.offsets[i]:data.offsets[i + 1]])
        batch = collate_feeds(examples)
        padding = batch["candidate_padding"]
        masked = padding | batch["loss_mask"] if mask is not None else padding
        torch.manual_seed(SEED + stage * 100_000 + step)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(batch)
        if position_bias is not None:
            prediction = prediction + position_bias[torch.bucketize(batch["position"].contiguous(), absolute)]
        loss = ranking_loss(prediction, batch["target"], masked, "listnet")
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss at step {step}")
        used_feeds += int(((batch["target"] > 0) & ~masked).any(dim=1).sum())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    return {"actual_steps": len(losses), "positive_feeds_in_loss": used_feeds, "mean_listnet": float(np.mean(losses))}


def score(model, data, evaluation, batch_size):
    model.eval()
    result = np.full(len(data.keys), np.nan, dtype=np.float32)
    sizes = np.diff(data.offsets)[evaluation]
    histories = np.diff(data.history_offsets)[evaluation]
    arranged = evaluation[np.lexsort((sizes, histories // 16))]
    with torch.inference_mode():
        for start in range(0, len(arranged), batch_size):
            ids = arranged[start:start + batch_size]
            batch = collate_feeds([data[int(i)] for i in ids])
            rows = np.concatenate([np.arange(data.offsets[i], data.offsets[i + 1]) for i in ids])
            result[rows] = model(batch)[~batch["candidate_padding"]].numpy()
    if int(np.isfinite(result).sum()) != int(sizes.sum()):
        raise ValueError("Missing candidate predictions")
    return data.keys.with_columns(
        pl.Series("target", data.targets.numpy(), dtype=pl.Int8),
        pl.Series("score", result),
    ).filter(pl.col("score").is_finite()).sort("feed_id", "item_id")


def evaluate(data, predicted, comparisons=None, segments=None):
    reference = pl.read_parquet(R02).sort("feed_id", "item_id")
    feed, item, y = (reference[k].to_numpy() for k in ("feed_id", "item_id", "target"))
    base = ordinal(feed, item, reference["score"].to_numpy())
    base_ndcg = per_feed_ndcg(feed, y, base)[1]
    feed_ids, counts = np.unique(feed, return_counts=True)
    meta = data.feeds.join(pl.DataFrame({"feed_id": feed_ids}), on="feed_id", how="semi").sort("feed_id")
    if not np.array_equal(feed_ids, meta["feed_id"].to_numpy()):
        raise ValueError("Metadata mismatch for official evaluation feeds")
    users = meta["user_id"].to_numpy()
    user_groups = np.where(users > 0, users, -1 - feed_ids.astype(np.int64))
    sid = pl.read_parquet(SID).join(meta.select("feed_id"), on="feed_id", how="semi").sort("feed_id")
    if not np.array_equal(feed_ids, sid["feed_id"].to_numpy()):
        raise ValueError("SID policy cache does not cover these evaluation feeds")
    np.testing.assert_allclose(base_ndcg, sid["r02"].to_numpy(), atol=1e-12, rtol=0)
    sid_active = (counts >= 51) & (counts <= 119)
    incumbent = np.where(sid_active, sid["deployment_behavioral"].to_numpy(), base_ndcg)
    metrics = {"r02": base_ndcg, "sid": incumbent}
    for arm, frame in predicted.items():
        keys = ["feed_id", "item_id", "target"]
        if not frame.select(keys).equals(reference.select(keys)):
            raise ValueError(f"Official candidate keys or labels differ for {arm}")
        rank = ordinal(feed, item, frame["score"].to_numpy())
        blend = per_feed_ndcg(feed, y, ordinal(feed, item, 3 * base + rank))[1]
        metrics[arm] = per_feed_ndcg(feed, y, rank)[1]
        metrics[f"blend_{arm}"] = blend
        metrics[f"preserve_sid_{arm}"] = np.where(sid_active, incumbent, blend)
    if comparisons is None:
        comparisons = (
            ("terminal", "matched"),
            ("terminal", "unmasked"),
            ("blend_terminal", "blend_matched"),
            ("blend_terminal", "blend_unmasked"),
            ("blend_terminal", "r02"),
            ("preserve_sid_terminal", "sid"),
        )
    early = meta["timestamp"].to_numpy() <= TUNE_END
    folds = {"early": early, "late": ~early}
    if segments is not None:
        if not np.array_equal(segments["feed_id"].to_numpy(), feed_ids):
            raise ValueError("Segment metadata must use the exact ordered evaluation feed keys")
        for name in segments.columns[1:]:
            members = segments[name].to_numpy()
            for wave, time_mask in (("early", early), ("late", ~early)):
                segment = time_mask & members
                if segment.any():
                    folds[f"{wave}_{name}"] = segment
    return {
        name: {"feeds": int(fold.sum()), "ndcg": {key: float(value[fold].mean()) for key, value in metrics.items()},
               "comparisons": {f"{a}_vs_{b}": paired_bootstrap((metrics[a] - metrics[b])[fold], user_groups[fold])
                               for a, b in comparisons}}
        for name, fold in folds.items()
    }


def run(args):
    torch.set_num_threads(args.threads)
    started = time.monotonic()
    anchor = torch.load(ANCHOR, map_location="cpu", weights_only=True)
    state = json.loads(ANCHOR.with_name("run.json").read_text())["pretraining"]
    if anchor["epoch"] != 0 or list(ABSOLUTE_BOUNDS) != state["position_upper_bounds"]:
        raise ValueError("Expected the original production anchor and position model")
    position_bias = torch.tensor(state["position_bias"])
    with TemporaryDirectory(prefix="avito-terminal-mask-") as scratch:
        production, source = load_production(anchor, Path(scratch), args.feeds_per_part)
    val = load_data(VAL, FEATURES, anchor)
    timestamps = val.feeds["timestamp"].to_numpy()
    if production.feeds["timestamp"].max() >= timestamps.min():
        raise ValueError("Production must precede randomized data")
    earlier = np.flatnonzero(timestamps <= FIT_END)
    evaluation = np.flatnonzero(timestamps > FIT_END)
    if (len(earlier), len(evaluation)) != (7543, 6880):
        raise ValueError("Unexpected chronological splits")
    randomized = np.random.default_rng(SEED).choice(earlier, args.randomized_feeds, replace=False)
    masks, balance = masks_for(production)
    print(json.dumps(balance), flush=True)
    pp = batches_for(production, np.arange(len(production)), args.batch_size, SEED)
    rp = batches_for(val, randomized, args.batch_size, SEED + 1)
    predicted, training = {}, {}
    for arm in ARMS:
        model = HistoryRanker(**anchor["model_params"])
        model.load_state_dict(anchor["state_dict"])
        first = fit(model, production, pp, masks[arm], position_bias, stage=0)
        second = fit(model, val, rp, None, None, stage=1)
        training[arm] = {"production": first, "randomized": second}
        print(json.dumps({"arm": arm, **training[arm]}), flush=True)
        predicted[arm] = score(model, val, evaluation, args.batch_size)
    if training["terminal"]["production"]["positive_feeds_in_loss"] != training["matched"]["production"]["positive_feeds_in_loss"]:
        raise ValueError("Matched arms do not have the same positive-feed loss budget")
    return {
        "seed": SEED, "production_feeds": len(production), "production_shards": source,
        "randomized_feeds": len(randomized), "batch_size": args.batch_size,
        "mask_balance": balance, "training": training, "splits": evaluate(val, predicted),
        "checkpoint_sha256": digest(ANCHOR), "elapsed_seconds": time.monotonic() - started,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feeds-per-part", type=int, default=1024)
    parser.add_argument("--randomized-feeds", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n")
