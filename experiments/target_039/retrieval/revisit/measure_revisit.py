"""Test explicit revisit and event diversity signals in deduplicated listing histories."""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from measure import (
    FIT_END,
    KEYS,
    R02,
    TUNE_END,
    VAL,
    design,
    fit_logit,
    load_vectors,
    ordinal,
    paired_statistics,
    per_feed_ndcg,
    unit,
)

TEST = Path("/tmp/avito-ml-cup-2026/neural-raw/test")
IDX = "item_id__embedding_idx"
HISTORY = ("item_id", IDX, "category_id", "event_type", "event_source")
FEATURES = [
    f"{group}_{stat}"
    for group in (
        "history",
        "repeated",
        "type",
        "source",
        "revisit",
        "fake_type",
        "fake_source",
        "fake_revisit",
    )
    for stat in ("mean", "max")
]


def groups_in_history(ids, indexes, categories, types, sources):
    by_item = {}
    for index, item in enumerate(ids):
        if item > 0:
            by_item.setdefault(item, []).append(index)
    count = np.empty(len(by_item), dtype=np.int32)
    age = np.empty_like(count)
    category = np.empty_like(count)
    vector = np.full_like(count, -1)
    indicators = np.zeros((len(by_item), 3), dtype=bool)
    for row, (key, occurrences) in enumerate(by_item.items()):
        first = occurrences[0]
        age[row] = first
        count[row] = len(occurrences)
        category[row] = categories[first]
        vector[row] = next((indexes[i] for i in occurrences if indexes[i] >= 0), -1)
        variants = (
            {types[i] for i in occurrences if types[i] > 0},
            {sources[i] for i in occurrences if sources[i] > 0},
        )
        indicators[row, :2] = [len(values) >= 2 for values in variants]
        intervals = zip(occurrences[:-1], occurrences[1:])
        indicators[row, 2] = any(
            len({i for i in ids[left + 1 : right] if i > 0 and i != key}) >= 3
            for left, right in intervals
            if right - left >= 4
        )
    return count, age, category, vector, indicators


def permute(count, age, category, valid, active, rng):
    frequency = np.minimum(count, 4)
    recency = np.searchsorted((32, 64), age, side="right")
    slab = ((category * 5 + frequency) * 3 + recency) * 2 + valid
    placebo = active.copy()
    for group in np.unique(slab):
        rows = np.flatnonzero(group == slab)
        if len(rows) > 1:
            placebo[rows] = active[rng.permutation(rows)]
    return placebo


def aggregates(affinity, keep, weights):
    if not keep.any():
        return np.zeros((len(affinity), 2), dtype=np.float32)
    candidate = affinity[:, keep]
    w = weights[keep] / weights[keep].sum()
    return np.column_stack([candidate @ w, candidate.max(1)])


def history_features(root, labeled):
    wanted = (IDX,) if not labeled else (IDX, "target")
    history = [pl.col(f"history__{name}").list.head(128) for name in HISTORY]
    source = (
        pl.scan_parquet(sorted((root / "impressions").glob("*.parquet")))
        .select(*KEYS, "timestamp", "user_id", *wanted, *history)
        .sort("feed_id")
        .collect()
    )
    vector_store = load_vectors(root)
    rng = np.random.default_rng(733)
    feature_rows = []
    metadata = []
    for row in source.iter_rows():
        feed, items, _, _, candidate_indexes, *rest = row
        groups = rest[1:] if labeled else rest
        count, age, category, index, flags = groups_in_history(*groups)
        positive_index = index >= 0
        h = np.zeros((len(index), vector_store.shape[1]), dtype=np.float32)
        h[positive_index] = unit(vector_store[index[positive_index]].astype(np.float32))
        valid = np.any(h != 0, 1)
        shuffled = permute(count, age, category, valid, flags, rng)
        if not np.array_equal(flags[valid].sum(0), shuffled[valid].sum(0)):
            raise ValueError("Event group coverage changed in the matched control")
        different = ((flags != shuffled).any(1) & valid).any()
        metadata.append(
            {
                "feed_id": feed,
                "distinct_with_vector": int(valid.sum()),
                "repeat_with_vector": bool(np.any(valid & (count >= 2))),
                "multi_type_available": bool(np.any(valid & flags[:, 0])),
                "multi_source_available": bool(np.any(valid & flags[:, 1])),
                "revisit_available": bool(np.any(valid & flags[:, 2])),
                "matched_permutation_changed": bool(different),
                "history_events": len(groups[0]),
            }
        )
        if not labeled:
            continue

        xi = np.asarray(candidate_indexes, dtype=np.int64)
        usable = (xi >= 0) & (np.asarray(items) > 0)
        candidates = np.zeros((len(items), vector_store.shape[1]), dtype=np.float32)
        candidates[usable] = unit(vector_store[xi[usable]].astype(np.float32))
        weight = np.exp2(-age.astype(np.float32) / 16)
        affinity = candidates @ h.T
        base = aggregates(affinity, valid, weight)
        groups = [
            (count >= 2),
            *flags.T,
            *shuffled.T,
        ]
        columns = [base]
        for group in groups:
            mask = valid & group
            columns.append(aggregates(affinity, mask, weight) if mask.any() else base)
        feature_rows.append(np.column_stack(columns))
    frame = pl.DataFrame(metadata)
    if not labeled:
        return None, frame
    flat = source.select(*KEYS, "timestamp", "user_id", "target").explode(
        "item_id", "target"
    )
    values = np.concatenate(feature_rows)
    return flat.with_columns(
        [pl.Series(name, data) for name, data in zip(FEATURES, values.T)]
    ).sort(KEYS), frame


def coverage(frame):
    return {
        "feeds": len(frame),
        **{
            name: frame[name].mean()
            for name in (
                "repeat_with_vector",
                "multi_type_available",
                "multi_source_available",
                "revisit_available",
                "matched_permutation_changed",
            )
        },
    }


def compare_models(scores, flags):
    fit = scores.filter(pl.col("timestamp") <= FIT_END)
    val = scores.filter(pl.col("timestamp") > FIT_END)
    xf, _, starts_fit, counts_fit = design(fit, True, FEATURES)
    xv, rank, starts, _ = design(val, False, FEATURES)
    feed, item, y, user, time = (
        val[name].to_numpy() for name in (*KEYS, "target", "user_id", "timestamp")
    )
    base = list(range(9))
    arms = {
        "dedup_control": base,
        "metadata": base + list(range(9, 15)),
        "matched_permutation": base + list(range(15, 21)),
    }
    reference = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(KEYS)
    reconstructed = ordinal(feed, item, rank)
    if not reference.select(KEYS).equals(val.select(KEYS)):
        raise ValueError("Archived r02 validation keys changed")
    np.testing.assert_array_equal(reconstructed, reference["score"].to_numpy())
    value = {"r02": reconstructed}
    weights = {}
    for name, cols in arms.items():
        w = fit_logit(xf[:, cols], starts_fit, counts_fit, fit["target"].to_numpy())
        weights[name] = w.tolist()
        value[name] = ordinal(feed, item, xv[:, cols] @ w)
    ndcg = {name: per_feed_ndcg(feed, y, score)[1] for name, score in value.items()}
    ids = pl.DataFrame({"feed_id": feed[starts], "early": time[starts] <= TUNE_END})
    merged = ids.join(
        flags, on="feed_id", how="left", validate="1:1", maintain_order="left"
    )
    early = merged["early"].to_numpy()
    intent_differs = merged["matched_permutation_changed"].to_numpy()
    user_blocks = np.where(
        user[starts] > 0, user[starts], -feed[starts].astype(np.int64) - 1
    )
    results = {}
    for name, sample in (("early", early), ("late", ~early)):
        results[name] = {
            "coverage": coverage(merged.filter(pl.Series(sample))),
            "ndcg": {key: float(val[sample].mean()) for key, val in ndcg.items()},
            "comparisons": {
                f"{arm}_vs_{control}": paired_statistics(
                    (ndcg[arm] - ndcg[control])[sample], user_blocks[sample]
                )
                for arm, control in (
                    ("metadata", "r02"),
                    ("metadata", "dedup_control"),
                    ("metadata", "matched_permutation"),
                    ("dedup_control", "r02"),
                )
            },
            "exploratory_gain_in_feeds_with_changed_permutation": paired_statistics(
                (ndcg["metadata"] - ndcg["matched_permutation"])[
                    sample & intent_differs
                ],
                user_blocks[sample & intent_differs],
            ),
        }
    return results, weights


if __name__ == "__main__":
    val, metadata = history_features(VAL, True)
    print(json.dumps({"all_val": coverage(metadata)}), flush=True)
    results, weights = compare_models(val, metadata)
    _, test = history_features(TEST, False)
    report = {
        "validation": results,
        "test_coverage": coverage(test),
        "coefficients": weights,
    }
    (HERE / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps({name: stats["ndcg"] for name, stats in results.items()}), flush=True
    )
