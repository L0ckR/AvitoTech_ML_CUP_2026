"""Test causal ordering in supplied histories by matching two same-kind held-out events."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
HISTORY = ["item_id", "item_id__embedding_idx", "category_id", "event_type", "event_source"]
LATE_AFTER = 1790233728


def read_context(items, indices, vectors):
    target = items[0]
    if target <= 0 or indices[0] < 0:
        return None
    target_vector = np.array(vectors[indices[0]], dtype=np.float32)
    target_norm = np.linalg.norm(target_vector)
    if not target_norm:
        return None
    seen = {target}
    context_item, context_index = [], []
    for item, index in zip(items[1:256], indices[1:256]):
        if item <= 0 or index < 0 or item in seen:
            continue
        seen.add(item)
        context_item.append(item)
        context_index.append(index)
    if len(context_index) < 48:
        return None
    matrix = vectors[context_index].astype(np.float32)
    norms = np.linalg.norm(matrix, axis=1)
    known = norms > 0
    if known.sum() < 48:
        return None
    matrix = matrix[known][:48] / norms[known][:48, None]
    centroids = np.stack([matrix[:16].mean(axis=0), matrix[32:48].mean(axis=0)])
    centroids /= np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-12)
    return target_vector / target_norm, centroids, set(np.array(context_item)[known][:48])


def check(raw, embedding_path, condition):
    vectors = np.memmap(embedding_path, dtype="int8", mode="r").reshape(-1, 128)
    rows = pl.scan_parquet(sorted((raw / "impressions").glob("part*.parquet"))).filter(condition)
    rows = rows.select("feed_id", "user_id", *["history__" + c for c in HISTORY]).sort("feed_id").collect()
    groups = defaultdict(list)
    users = set()
    for feed, user, items, indices, cats, types, sources in rows.iter_rows():
        if user <= 0 or user in users or len(items) < 49:
            continue
        context = read_context(items, indices, vectors)
        if context is not None:
            users.add(user)
            groups[(cats[0], types[0], sources[0])].append((items[0], *context))
    recent, distant, correct_margin = [], [], []
    rng = np.random.default_rng(20261118)
    for key, bucket in sorted(groups.items()):
        permutation = rng.permutation(len(bucket))
        for a, b in zip(permutation[::2], permutation[1::2]):
            target_a, vector_a, context_a, used_a = bucket[a]
            target_b, vector_b, context_b, used_b = bucket[b]
            if target_a == target_b or target_a in used_b or target_b in used_a:
                continue
            margin = (context_a - context_b) @ (vector_a - vector_b)
            recent.append(np.sign(margin[0]))
            distant.append(np.sign(margin[1]))
            correct_margin.append(margin)
    accuracy_recent = (np.array(recent) + 1) / 2
    accuracy_distant = (np.array(distant) + 1) / 2
    samples = np.column_stack([accuracy_recent, accuracy_distant, accuracy_recent - accuracy_distant, correct_margin])
    bootstrap = np.empty((5000, samples.shape[1]))
    for start in range(0, len(bootstrap), 50):
        ix = rng.integers(len(samples), size=(50, len(samples)))
        bootstrap[start:start + 50] = samples[ix].mean(axis=1)
    result = {"feeds_screened": rows.height, "eligible_distinct_users": len(users), "pairs": len(samples)}
    for i, name in enumerate(["recent_accuracy", "distant_accuracy", "accuracy_difference", "recent_margin", "distant_margin"]):
        result[name] = {"estimate": float(samples[:, i].mean()), "ci95": np.quantile(bootstrap[:, i], [.025, .975]).tolist()}
    for name, arr in [("recent_vs_chance", accuracy_recent - .5), ("recent_vs_distant", accuracy_recent - accuracy_distant)]:
        positive = (arr > 0).sum()
        nonzero = (arr != 0).sum()
        result[name] = {"nonzero_pairs": int(nonzero), "positive": int(positive), "p_two_sided": binomtest(positive, nonzero).pvalue}
    return result


if __name__ == "__main__":
    production = Path("/tmp/avito-ml-cup-2026/neural-raw/train")
    validation = Path("/tmp/avito-model-plan/real_val")
    results = {
        "production": check(production, production / "item_embeddings/data.memmap", pl.col("feed_id") % 8 == 0),
        "late": check(validation, validation / "data.memmap", pl.col("timestamp") > LATE_AFTER),
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results))
