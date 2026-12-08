"""Frozen seed 666. Measure history ablations and paired epoch-0 vs epoch-5 NDCG."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/neural_fulltrain_20261117"))
from compare import ordinal, paired_bootstrap, per_feed_ndcg
from neural_data import FeedData, collate_feeds
from neural_model import HistoryRanker

NAMES = ["clean", "reverse_history", "mask_history", "pretrained_clean"]
HISTORY_KEYS = ["history_embeddings", "history_category", "history_type", "history_source"]


def reverse_history(batch):
    padding = batch["history_padding"]
    pos = torch.arange(padding.shape[1])[None, :]
    reverse = (~padding).sum(dim=1)[:, None] - 1 - pos
    lookup = torch.where(padding, pos, reverse)
    out = batch.copy()
    for key in HISTORY_KEYS:
        value = batch[key]
        index = lookup if value.ndim == 2 else lookup[:, :, None].expand_as(value)
        out[key] = torch.gather(value, 1, index)
    return out


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = HistoryRanker(**checkpoint["model_params"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), checkpoint


def run(args):
    started = time.monotonic()
    torch.set_num_threads(args.threads)
    model, tuned = load_model(args.model_dir / "model.pt")
    pretrained, epoch0 = load_model(args.model_dir / "pretrained.pt")
    assert tuned["normalization"] == epoch0["normalization"] and tuned["feature_names"] == epoch0["feature_names"]
    assert epoch0["epoch"] == 0
    data = FeedData(args.raw, features=args.features, history_limit=tuned["model_params"]["history_limit"],
                    feature_names=tuned["feature_names"], prior_table=args.priors)
    data.set_normalization(tuned["normalization"])
    feeds = data.feeds.filter(pl.col("timestamp") > 1790110848)
    idx = np.flatnonzero(data.feeds["timestamp"].to_numpy() > 1790110848)
    assert len(idx) == 6880
    # Group similar shapes to avoid allocating attention matrices for unneeded padding.
    n_history = np.diff(data.history_offsets)[idx]
    n_candidates = np.diff(data.offsets)[idx]
    idx = idx[np.lexsort((n_candidates, n_history // 16))]
    if args.limit:
        idx = idx[np.linspace(0, len(idx) - 1, args.limit, dtype=int)]
    total = len(data.keys)
    scores = {name: np.full(total, np.nan, dtype=np.float32) for name in NAMES}
    print(f"Prepared {len(idx)} feeds in {time.monotonic()-started:.1f}s", flush=True)
    scoring_started = time.monotonic()
    with torch.inference_mode():
        for j in range(0, len(idx), args.batch):
            ix = idx[j:j + args.batch]
            batch = collate_feeds([data[idx_] for idx_ in ix])
            rows = np.concatenate([np.arange(data.offsets[i], data.offsets[i + 1]) for i in ix])
            valid = ~batch["candidate_padding"]
            for name, network, inputs in [
                ("clean", model, batch),
                ("reverse_history", model, reverse_history(batch)),
                ("mask_history", model, {**batch, "history_padding": torch.ones_like(batch["history_padding"])}),
                ("pretrained_clean", pretrained, batch),
            ]:
                values = network(inputs)[valid].numpy()
                assert np.isfinite(values).all()
                scores[name][rows] = values
            if j % (32 * args.batch) == 0:
                print(f"Scored {min(j + args.batch,len(idx))}/{len(idx)} ({time.monotonic()-scoring_started:.1f}s)", flush=True)
    flat = data.keys.with_columns(pl.Series("target", data.targets.numpy().astype(np.int8)),
                                  *[pl.Series(k, v) for k, v in scores.items()]).filter(pl.col("clean").is_finite()).sort("feed_id", "item_id")
    raw_reference = pl.read_parquet(args.reference).sort("feed_id", "item_id")
    raw_reference = raw_reference.join(flat.select("feed_id").unique(), on="feed_id", how="semi")
    assert raw_reference.select("feed_id", "item_id", "target").equals(flat.select("feed_id", "item_id", "target"))
    feed, item, y, clean = (flat[k].to_numpy() for k in ["feed_id", "item_id", "target", "clean"])
    ref = raw_reference["score"].to_numpy()
    assert np.isfinite(ref).all()
    ref_rank, clean_rank = ordinal(feed, item, ref), ordinal(feed, item, clean)
    fids, at = np.unique(feed, return_index=True)
    users = feeds.join(pl.DataFrame({"feed_id": fids}), on="feed_id", how="semi").sort("feed_id")
    assert np.array_equal(users["feed_id"].to_numpy(), fids)
    group = np.where(users["user_id"].to_numpy() == 0, -1 - fids, users["user_id"].to_numpy())
    metrics = {name: per_feed_ndcg(feed, y, flat[name].to_numpy())[1] for name in NAMES}
    metrics["published"] = per_feed_ndcg(feed, y, ref)[1]
    score_diff = np.abs(clean - ref)
    sizes = np.diff(np.r_[at, len(feed)])
    top1 = ref_rank == np.repeat(sizes, sizes)
    parity = {"max_logit_diff": float(score_diff.max()), "mean_abs_logit_diff": float(score_diff.mean()),
              "p99_abs_logit_diff": float(np.quantile(score_diff, .99)), "fraction_candidate_rank_equal": float(np.mean(ref_rank == clean_rank)),
              "fraction_feeds_all_ranks_equal": float(np.mean(np.logical_and.reduceat(ref_rank == clean_rank, at))),
              "fraction_top1_equal": float(np.mean(clean_rank[top1] == ref_rank[top1])),
              "max_candidate_rank_difference": int(np.abs(clean_rank - ref_rank).max())}
    split = {}
    for label, mask in [("tuning", users["timestamp"].to_numpy() <= 1790233728),
                        ("late", users["timestamp"].to_numpy() > 1790233728)]:
        deltas = {}
        for variant in ["reverse_history", "mask_history", "published", "pretrained_clean"]:
            deltas[variant] = paired_bootstrap((metrics[variant] - metrics["clean"])[mask], group[mask])
            if variant == "pretrained_clean":
                d = -deltas[variant]["delta_ndcg"]
                lo, hi = deltas[variant]["ci95"]
                deltas["fine_tuning_gain"] = {"delta_ndcg": d, "ci95": [-hi, -lo]}
        split[label] = {"feeds": int(mask.sum()), "ndcg": {k: float(v[mask].mean()) for k,v in metrics.items()},
                        "delta_to_clean": deltas}
    result = {"seed": 666, "epoch": tuned["epoch"], "device": "CPU FP32", "rows": len(flat),
              "elapsed_seconds": time.monotonic() - started, "parity": parity, "splits": split,
              "checkpoint_sha256": {f: hashlib.sha256((args.model_dir / f).read_bytes()).hexdigest()
                                    for f in ["model.pt", "pretrained.pt"]}}
    if not args.limit and (parity["fraction_top1_equal"] < .999 or parity["fraction_candidate_rank_equal"] < .995):
        raise ValueError(f"Published validation parity failed: {parity}")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("/tmp/avito-model-plan/real_val"))
    p.add_argument("--features", type=Path, default=Path("/tmp/avito-ml-cup-2026/prep-r01-output/features/val"))
    p.add_argument("--priors", type=Path, default=ROOT / "solution/item_priors.parquet")
    p.add_argument("--model-dir", type=Path, default=ROOT / "solution/history-neural-fulltrain-r02/seed-666")
    p.add_argument("--reference", type=Path, default=Path("/tmp/avito-fulltrain/results/train-r02/seed-666/validation_predictions.parquet"))
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("results.json"))
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--limit", type=int, default=0, help="Smoke-test on a deterministic subset")
    args = p.parse_args()
    args.out.write_text(json.dumps(run(args), indent=2) + "\n")
