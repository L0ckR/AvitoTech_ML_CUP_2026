"""Held-out c2 predictability of a frozen, two-level residual codebook."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from quantize import K, TRAIN, encode, load_vectors

VAL = Path("/tmp/avito-model-plan/real_val")
TEST = Path("/tmp/avito-ml-cup-2026/neural-raw/test")
N_CATEGORIES = 128
ALPHA = 64
NBOOT = 2000


def files(root):
    return sorted((root / "impressions").glob("*.parquet"))


def candidate_slots(root):
    return (
        pl.scan_parquet(files(root))
        .select(
            "feed_id", "timestamp", "item_id", "category_id", "item_id__embedding_idx"
        )
        .explode("item_id", "category_id", "item_id__embedding_idx")
        .collect(engine="streaming")
    )


def one_slot(candidates):
    return (
        candidates.filter(
            (pl.col("item_id") > 0)
            & (pl.col("category_id") > 0)
            & (pl.col("item_id__embedding_idx") >= 0)
        )
        .sort("timestamp", "feed_id", "item_id__embedding_idx", "category_id")
        .unique("item_id", keep="first")
        .sort("item_id")
    )


def id_set(x):
    return np.unique(x[x > 0])


def as_key(vector):
    x = np.ascontiguousarray(vector)
    return x.view(np.dtype((np.void, x.dtype.itemsize * x.shape[1]))).reshape(-1)


def overlap(a, b):
    n = len(np.intersect1d(a, b, assume_unique=True))
    return {
        "unique_left": len(a),
        "unique_right": len(b),
        "common": n,
        "common_fraction_right": n / len(b),
    }


def occupancy(cat, codes):
    cell = codes[:, 0].astype(np.int64) * K + codes[:, 1]
    n = np.bincount(cell, minlength=K * K)
    return {
        "items": len(cat),
        "categories": len(np.unique(cat)),
        "first_codes": len(np.unique(codes[:, 0])),
        "second_codes": len(np.unique(codes[:, 1])),
        "code_pairs_out_of_4096": int((n > 0).sum()),
        "occupied_pair_count_q10_median_q90": np.quantile(
            n[n > 0], [0.1, 0.5, 0.9]
        ).tolist(),
    }


def tabulate(cat, code1, code2):
    idx = (cat.astype(np.int64) * K + code1) * K + code2
    return np.bincount(idx, minlength=N_CATEGORIES * K * K).reshape(N_CATEGORIES, K, K)


def encode_slots(slots, table, books, fit_keys=None):
    categories = slots["category_id"].to_numpy()
    indices = slots["item_id__embedding_idx"].to_numpy()
    codes = np.empty((len(slots), 2), dtype=np.int16)
    match = np.zeros(len(slots), dtype=bool)
    for start in range(0, len(slots), 32768):
        sl = slice(start, start + 32768)
        vectors = table[indices[sl]]
        codes[sl] = encode(vectors, books)
        if fit_keys is not None:
            k = as_key(vectors)
            ix = np.minimum(np.searchsorted(fit_keys, k), len(fit_keys) - 1)
            match[sl] = fit_keys[ix] == k
    return categories, codes, match


def backoff(count, prior):
    return (count + ALPHA * prior) / (count.sum(axis=-1, keepdims=True) + ALPHA)


def evaluate(held, predictions):
    obs = np.nonzero(held)
    weight = held[obs]
    total = int(weight.sum())
    labels = obs[-1]
    matrices = []
    summary = {}
    for name, probs in predictions.items():
        probs = np.broadcast_to(probs, held.shape)
        bits = -np.log2(probs[obs])
        accuracy = (np.argmax(probs, axis=-1)[obs[:2]] == labels).astype(float)
        matrices.append(np.column_stack((bits, accuracy)))
        summary[name] = {
            "bits_per_item": float(np.average(bits, weights=weight)),
            "accuracy": float(np.average(accuracy, weights=weight)),
        }
    left = list(predictions).index("category_prefix")
    gain = []
    comparators = ["global", "category", "within_category_shuffled_prefix"]
    for name in comparators:
        right = list(predictions).index(name)
        gain.extend(
            [
                matrices[right][:, 0] - matrices[left][:, 0],
                matrices[left][:, 1] - matrices[right][:, 1],
            ]
        )
    gain = np.stack(gain, axis=1)
    point = np.average(gain, axis=0, weights=weight)
    rng = np.random.default_rng(17541)
    boot = np.empty((NBOOT, gain.shape[1]))
    for start in range(0, NBOOT, 20):
        counts = rng.multinomial(total, weight / total, size=min(20, NBOOT - start))
        boot[start : start + len(counts)] = counts @ gain / total
    stats = {}
    for j, name in enumerate(comparators):
        stats[name] = {}
        for k, metric in enumerate(("bits_saved_per_item", "top1_accuracy_gain")):
            col = 2 * j + k
            stats[name][metric] = {
                "estimate": float(point[col]),
                "ci95": np.quantile(boot[:, col], [0.025, 0.975]).tolist(),
            }
    return summary, stats


def main():
    book = HERE.parent / "codebooks.npz"
    provenance = json.loads((HERE.parent / "quantizer.json").read_text())
    assert [p.name for p in files(TRAIN)] == provenance["parts"]
    with np.load(book) as archive:
        books = (archive["first"], archive["second"])
    train = candidate_slots(TRAIN)
    train_ids = id_set(train["item_id"].to_numpy())
    all_indices = np.unique(train["item_id__embedding_idx"].to_numpy())
    all_indices = all_indices[all_indices >= 0]
    assert len(all_indices) == provenance["unique_production_candidate_vector_indices"]
    selected = np.sort(
        np.random.default_rng(17540).choice(all_indices, 65536, replace=False)
    )
    mm = load_vectors(TRAIN)
    fit_vectors = mm[selected]
    fit_vectors = fit_vectors[fit_vectors.any(1)]
    assert len(fit_vectors) == provenance["training_vectors"]
    fit_keys = np.unique(as_key(fit_vectors))
    train_slots = one_slot(train)
    train_stats = {
        "candidate_slots": len(train),
        "unique_positive_id": len(train_ids),
        "chosen_slots": len(train_slots),
        "time": [train["timestamp"].min(), train["timestamp"].max()],
    }
    cat, codes, _ = encode_slots(train_slots, mm, books)
    mask = codes[:, 0] >= 0
    cat, codes = cat[mask], codes[mask]
    assert np.all(codes >= 0)
    train_stats |= occupancy(cat, codes)
    print("train", train_stats, flush=True)
    counts = tabulate(cat, codes[:, 0], codes[:, 1])
    rng = np.random.default_rng(20261118)
    shuffled = codes[:, 0].copy()
    for c in np.unique(cat):
        ix = np.flatnonzero(cat == c)
        shuffled[ix] = rng.permutation(shuffled[ix])
    placebo = tabulate(cat, shuffled, codes[:, 1])
    assert np.array_equal(counts.sum(1), placebo.sum(1)) and np.array_equal(
        counts.sum(2), placebo.sum(2)
    )
    global_counts = counts.sum((0, 1))
    pglobal = (global_counts + 1) / (global_counts.sum() + K)
    pcat = backoff(counts.sum(1), pglobal)
    models = {
        "global": pglobal[None, None, :],
        "category": pcat[:, None, :],
        "category_prefix": backoff(counts, pcat[:, None, :]),
        "within_category_shuffled_prefix": backoff(placebo, pcat[:, None, :]),
    }
    for p in models.values():
        np.testing.assert_allclose(p.sum(-1), 1)
    va = candidate_slots(VAL)
    assert train_stats["time"][1] < va["timestamp"].min()
    val_ids = id_set(va["item_id"].to_numpy())
    val_slots = one_slot(va)
    ids = val_slots["item_id"].to_numpy()
    new = ~np.isin(ids, train_ids, assume_unique=True)
    cat, vals, fit_match = encode_slots(val_slots, load_vectors(VAL), books, fit_keys)
    valid = vals[:, 0] >= 0
    keep = new & valid & ~fit_match
    held = tabulate(cat[keep], vals[keep, 0], vals[keep, 1])
    perf, contrast = evaluate(held, models)
    te = (
        pl.scan_parquet(files(TEST))
        .select(pl.col("item_id").explode())
        .filter(pl.col("item_id") > 0)
        .unique()
        .sort("item_id")
        .collect(engine="streaming")["item_id"]
        .to_numpy()
    )
    context_n = counts.sum(2)[cat[keep], vals[keep, 0]]
    result = {
        "frozen_book_sha256": hashlib.sha256(book.read_bytes()).hexdigest(),
        "source_file_count": len(files(TRAIN)),
        "fit_indices": len(selected),
        "fit_distinct_exact_vector_bytes": len(fit_keys),
        "train": train_stats,
        "val": {
            "candidate_slots": len(va),
            "chosen_slots": len(val_slots),
            "chosen_slots_eligible_vectors": int(valid.sum()),
            "new_ids_with_eligible_vec": int((valid & new).sum()),
            "new_eligible_ids_with_book_fit_exact_vec": int(
                (valid & new & fit_match).sum()
            ),
            "time": [va["timestamp"].min(), va["timestamp"].max()],
            **occupancy(cat[keep], vals[keep]),
            "zero_train_context_count": int((context_n == 0).sum()),
            "training_item_count_in_heldout_context_q10_median_q90": np.quantile(
                context_n, [0.1, 0.5, 0.9]
            ).tolist(),
        },
        "overlap_all_slot_positive_ids": {
            "train16_to_val": overlap(train_ids, val_ids),
            "train16_to_test": overlap(train_ids, te),
            "val_to_test": overlap(val_ids, te),
        },
        "performance": perf,
        "paired_prefix_vs": contrast,
        "bootstrap_item_replicates": NBOOT,
        "eligible_train_contexts": int(np.count_nonzero(counts.sum(2))),
        "val_contexts": int(np.count_nonzero(held.sum(2))),
        "train_cat_c1_c2_nonempty": int(np.count_nonzero(counts)),
        "heldout_cat_c1_c2_nonempty": int(np.count_nonzero(held)),
    }
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print("complete", flush=True)


if __name__ == "__main__":
    main()
