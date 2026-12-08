"""Compare full-slate and independent-candidate attention in a frozen r02 seed."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments/neural_fulltrain_20261117")]
from compare import digest, ordinal, paired_bootstrap, per_feed_ndcg
from neural_data import FeedData, collate_feeds
from neural_model import HistoryRanker
from neural_train import FIT_END, TUNE_END

TMP = Path("/tmp/avito-ml-cup-2026")
ORIGINAL = Path("/tmp/avito-fulltrain/results/train-r02")
SID = ROOT / "solution/sid-next-item-20261118/per_feed.parquet"
SEEDS = (666, 42, 2026)
LABEL_KEYS = ["feed_id", "item_id", "target"]


def mask_other_candidates(module, args, kwargs):
    mask = kwargs["mask"].clone()
    prefix = int(mask[0].logical_not().sum())
    count = len(mask) - prefix
    mask[prefix:, prefix:] = ~torch.eye(count, dtype=torch.bool, device=mask.device)
    return args, {**kwargs, "mask": mask}


def collect(data, model, indices, batch_size):
    clean = np.full(len(data.keys), np.nan, dtype=np.float32)
    independent = clean.copy()
    history_size = np.diff(data.history_offsets)[indices]
    candidate_size = np.diff(data.offsets)[indices]
    indices = indices[np.lexsort((candidate_size, history_size // 16))]
    start = time.monotonic()
    with torch.inference_mode():
        for start_index in range(0, len(indices), batch_size):
            picked = indices[start_index:start_index + batch_size]
            batch = collate_feeds([data[index] for index in picked])
            rows = np.concatenate([np.arange(data.offsets[i], data.offsets[i + 1]) for i in picked])
            valid = ~batch["candidate_padding"]
            clean[rows] = model(batch)[valid].numpy()
            hook = model.encoder.register_forward_pre_hook(mask_other_candidates, with_kwargs=True)
            try:
                independent[rows] = model(batch)[valid].numpy()
            finally:
                hook.remove()
            if start_index % (128 * batch_size) == 0:
                print(f"Scored {min(start_index + batch_size, len(indices))}/{len(indices)} feeds in "
                      f"{time.monotonic() - start:.1f}s", flush=True)
    keep = np.isfinite(clean)
    expected_candidates = int(candidate_size.sum())
    if keep.sum() != expected_candidates or not np.array_equal(keep, np.isfinite(independent)):
        raise ValueError("Scored candidates differ from the full set of selected feeds")
    return data.keys.with_columns(
        pl.Series("target", data.targets.numpy(), dtype=pl.Int8),
        pl.Series("cpu_clean", clean),
        pl.Series("independent", independent),
    ).filter(pl.Series(keep)).sort("feed_id", "item_id")


def compare(data, predicted, original, seed, sid):
    feed, item, target = (predicted[key].to_numpy() for key in LABEL_KEYS)
    feed_ids, offsets, sizes = np.unique(feed, return_index=True, return_counts=True)
    requested = pl.DataFrame({"feed_id": feed_ids}).with_columns(
        pl.col("feed_id").cast(data.feeds.schema["feed_id"])
    )
    meta = data.feeds.join(requested, on="feed_id", how="semi").sort("feed_id")
    if not np.array_equal(meta["feed_id"].to_numpy(), feed_ids):
        raise ValueError("Metadata and scored feed IDs mismatch")
    labels = predicted.select(pl.col("feed_id", "item_id").cast(pl.Int64), pl.col("target"))
    references = {}
    for s in SEEDS:
        ref = pl.read_parquet(original / f"seed-{s}/validation_predictions.parquet").join(
            requested, on="feed_id", how="semi"
        ).sort("feed_id", "item_id")
        ref_labels = ref.select(pl.col("feed_id", "item_id").cast(pl.Int64), pl.col("target").cast(pl.Int8))
        if not labels.equals(ref_labels):
            raise ValueError(f"Archived labels or candidate keys mismatch for seed {s}")
        references[s] = ref["score"].to_numpy()

    archive_ranks = {key: ordinal(feed, item, value) for key, value in references.items()}
    clean_rank = ordinal(feed, item, predicted["cpu_clean"].to_numpy())
    independent_rank = ordinal(feed, item, predicted["independent"].to_numpy())
    total = sum(archive_ranks.values())
    other_seeds = total - archive_ranks[seed]
    scores = {
        "archived_seed": references[seed],
        "cpu_clean": predicted["cpu_clean"].to_numpy(),
        "independent_seed": predicted["independent"].to_numpy(),
        "r02": ordinal(feed, item, total),
        "ensemble_cpu_clean": ordinal(feed, item, other_seeds + clean_rank),
        "ensemble_independent": ordinal(feed, item, other_seeds + independent_rank),
    }
    metrics = {key: per_feed_ndcg(feed, target, score)[1] for key, score in scores.items()}
    sid_metrics = pl.read_parquet(sid).join(requested, on="feed_id", how="semi").sort("feed_id")
    if not np.array_equal(sid_metrics["feed_id"].to_numpy(), feed_ids):
        raise ValueError("SID validation cache does not cover evaluation feeds")
    np.testing.assert_allclose(sid_metrics["r02"], metrics["r02"], rtol=0, atol=1e-12)
    uses_sid = (sizes >= 51) & (sizes <= 119)
    deployed = sid_metrics["deployment_behavioral"].to_numpy()
    metrics["sid_incumbent"] = np.where(uses_sid, deployed, metrics["r02"])
    metrics["independent_preserve_sid"] = np.where(uses_sid, deployed, metrics["ensemble_independent"])

    users = meta["user_id"].to_numpy()
    groups = np.where(users > 0, users, -1 - feed_ids.astype(np.int64))
    splits = {}
    early = meta["timestamp"].to_numpy() <= TUNE_END
    for name, mask in (("early", early), ("late", ~early)):
        if not mask.any():
            continue
        pairs = [
            ("independent_seed", "cpu_clean"),
            ("ensemble_independent", "ensemble_cpu_clean"),
            ("ensemble_independent", "r02"),
            ("independent_preserve_sid", "sid_incumbent"),
        ]
        splits[name] = {
            "feeds": int(mask.sum()),
            "rows": int(sizes[mask].sum()),
            "ndcg": {key: float(value[mask].mean()) for key, value in metrics.items()},
            "comparisons": {
                f"{candidate}_vs_{baseline}": paired_bootstrap(
                    (metrics[candidate] - metrics[baseline])[mask], groups[mask]
                )
                for candidate, baseline in pairs
            },
        }
        clean = metrics["ensemble_cpu_clean"][mask]
        independent = metrics["ensemble_independent"][mask]
        splits[name]["oracle_choose_attention_mode_delta"] = float(np.maximum(clean, independent).mean() - clean.mean())

    return {
        "seed": seed,
        "comparison": "All candidate features preserved; only candidate-to-other-candidate attention disabled.",
        "cpu_archive_rank_parity": float(np.mean(clean_rank == archive_ranks[seed])),
        "cpu_archive_top1_parity": float(np.mean(~np.logical_or.reduceat(
            (archive_ranks[seed] == np.repeat(sizes, sizes)) & (clean_rank != archive_ranks[seed]), offsets
        ))),
        "splits": splits,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=666, choices=SEEDS)
    parser.add_argument("--original", type=Path, default=ORIGINAL)
    parser.add_argument("--raw", type=Path, default=Path("/tmp/avito-model-plan/real_val"))
    parser.add_argument("--features", type=Path, default=TMP / "prep-r01-output/features/val")
    parser.add_argument("--priors", type=Path, default=ROOT / "solution/item_priors.parquet")
    parser.add_argument("--sid", type=Path, default=SID)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, help="Evaluate a deterministic subset for a smoke test.")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    checkpoint_path = args.original / f"seed-{args.seed}/model.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = HistoryRanker(**checkpoint["model_params"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    data = FeedData(
        args.raw, history_limit=checkpoint["model_params"]["history_limit"],
        features=args.features, feature_names=checkpoint["feature_names"], prior_table=args.priors,
    )
    data.set_normalization(checkpoint["normalization"])
    indices = np.flatnonzero(data.feeds["timestamp"].to_numpy() > FIT_END)
    if len(indices) != 6880:
        raise ValueError("Expected 6,880 official post-fit validation feeds")
    if args.limit is not None:
        chronological = indices[np.argsort(data.feeds["timestamp"].to_numpy()[indices])]
        indices = chronological[np.linspace(0, len(indices) - 1, args.limit, dtype=int)]
    scores = collect(data, model, indices, args.batch_size)
    report = compare(data, scores, args.original, args.seed, args.sid)
    if report["cpu_archive_rank_parity"] < .995:
        raise ValueError("Unmodified inference did not reproduce the pinned checkpoint")
    report["checkpoint_sha256"] = digest(checkpoint_path)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
