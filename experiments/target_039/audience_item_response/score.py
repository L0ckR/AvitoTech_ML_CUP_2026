"""Materialize production audience-response features on the official randomized slates."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from research.semantic_ids_20261118.quantize import load_vectors

RAW = Path("/tmp/avito-model-plan/real_val")
KEY_DIR = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features/val")
WORK = Path("/tmp/avito-audience-response-039")
KEYS = ["feed_id", "item_id"]
ITEM_COLUMNS = ["item_id", "category_id", "item_id__embedding_idx"]
FIT_END = 1790110848
TUNE_END = 1790233728


def arrays(frame, vectors):
    if frame["feed_id"].n_unique() != frame.height or frame.null_count().to_numpy().any():
        raise ValueError("Missing columns or repeated feed IDs in a raw shard")
    sizes = frame["item_id"].list.len().to_numpy()
    if (sizes == 0).any() or any(
        not np.array_equal(frame[c].list.len().to_numpy(), sizes) for c in ITEM_COLUMNS[1:]
    ):
        raise ValueError("Candidate lists are empty or their lengths disagree")
    if not (frame["user_embedding"].list.len().to_numpy() == vectors.shape[1]).all():
        raise ValueError("Unexpected user-vector width")
    users = frame["user_embedding"].explode().to_numpy().reshape(len(frame), -1)
    flat = frame.select(ITEM_COLUMNS).explode(ITEM_COLUMNS)
    if flat.null_count().to_numpy().any() or not np.isfinite(users).all():
        raise ValueError("Missing entries in raw arrays")
    ids = flat["item_id"].to_numpy()
    indices = flat["item_id__embedding_idx"].to_numpy()
    present = (indices >= 0) & (ids > 0)
    if (indices >= len(vectors)).any() or (indices < -1).any():
        raise ValueError("Item-vector index outside official memmap")
    items = np.zeros((len(ids), vectors.shape[1]), dtype=vectors.dtype)
    items[present] = vectors[indices[present]]
    feed_index = np.repeat(np.arange(len(frame)), sizes)
    return users, items, flat, present, feed_index


def score_shard(bank, frame, vectors, check_order):
    users, items, flat, present, feed_index = arrays(frame, vectors)
    cats = flat["category_id"].to_numpy()
    scores = bank.score(users, items, cats, feed_index)
    valid = np.asarray(scores["valid"], bool)
    signal = np.asarray(scores["signal"], np.float32)
    placebo = np.asarray(scores["placebo"], np.float32)
    if any(s.shape != (len(flat),) for s in [valid, signal, placebo]):
        raise ValueError("Bank output shape disagrees with candidate keys")
    if not np.isfinite(signal).all() or not np.isfinite(placebo).all():
        raise ValueError("Nonfinite response scores")
    available = present & np.any(items != 0, axis=1) & np.any(users != 0, axis=1)[feed_index]
    if (valid & ~available).any() or (signal[~valid] != 0).any() or (placebo[~valid] != 0).any():
        raise ValueError("Missing input or unsupported bank cell received evidence")
    if check_order:
        rng = np.random.default_rng(9157)
        order = rng.permutation(len(flat))[:1024]
        check = bank.score(users, items[order], cats[order], feed_index[order])
        if not np.array_equal(valid[order], check["valid"]) or any(
            not np.allclose(scores[k][order], check[k], atol=1e-6, rtol=1e-6)
            for k in ["signal", "placebo"]
        ):
            raise ValueError("Bank response changed after permuting candidate rows")
    return pl.DataFrame({
        "feed_id": frame["feed_id"].to_numpy()[feed_index],
        "item_id": flat["item_id"],
        "signal": signal,
        "placebo": placebo,
        "timestamp": frame["timestamp"].to_numpy()[feed_index],
        "valid": valid,
        "has_vectors": available,
        "missing_item_index": ~present,
    })


def main():
    from experiments.target_039.audience_item_response.bank import Bank

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--keys", type=Path, default=KEY_DIR)
    parser.add_argument("--bank", type=Path, default=WORK / "bank.npz")
    parser.add_argument("--output", type=Path, default=WORK / "rows.parquet")
    args = parser.parse_args()
    bank = Bank.load(args.bank)
    vectors = load_vectors(args.raw)
    paths = sorted((args.raw / "impressions").glob("*.parquet"))
    if len(paths) != 64:
        raise ValueError("Expected all 64 official randomized shards")
    scored = []
    for index, path in enumerate(paths):
        frame = pl.read_parquet(path, columns=["feed_id", "timestamp", "user_embedding", *ITEM_COLUMNS])
        scored.append(score_shard(bank, frame, vectors, check_order=index == 0))
    result = pl.concat(scored).sort(KEYS)
    keys = result.select(KEYS)
    independent_keys = pl.scan_parquet(args.keys / "*.parquet").select(KEYS).sort(KEYS).collect()
    if (
        len(keys) != 1_389_971 or keys["feed_id"].n_unique() != 14_423
        or keys.n_unique() != len(keys) or not keys.equals(independent_keys)
    ):
        raise ValueError("Sorted keys disagree with the official candidate universe")
    coverage = (
        result.with_columns(
            pl.when(pl.col("timestamp") <= FIT_END).then(pl.lit("fit"))
            .when(pl.col("timestamp") <= TUNE_END).then(pl.lit("early"))
            .otherwise(pl.lit("late")).alias("split")
        ).group_by("split").agg(
            pl.len().alias("rows"), pl.col("feed_id").n_unique().alias("feeds"),
            pl.col("valid").sum().alias("supported_rows"),
            pl.col("feed_id").filter(pl.col("valid")).n_unique().alias("supported_feeds"),
            pl.col("missing_item_index").sum(), pl.col("has_vectors").sum(),
            (pl.col("signal") != pl.col("placebo")).sum().alias("different_rows"),
        ).sort("split").to_dicts()
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    partial = args.output.with_suffix(".partial")
    result.select(*KEYS, "signal", "placebo").write_parquet(partial, compression="zstd")
    partial.replace(args.output)
    report = {
        "raw": str(args.raw), "independent_keys": str(args.keys), "bank": str(args.bank),
        "bank_sha256": hashlib.sha256(args.bank.read_bytes()).hexdigest(),
        "rows_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "checked_key_equality": True, "checked_permuted_candidate_sample": 1024,
        "coverage": coverage,
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
