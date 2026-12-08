"""Compare two points in the same user's history, with both target categories matched."""
import json

import numpy as np
import polars as pl
from scipy.stats import binomtest

from check import HERE, LATE_AFTER, Path


def context(window_items, window_indices, excluded, vectors):
    indices = {}
    for item, index in zip(window_items, window_indices):
        if index >= 0 and item > 0 and item not in excluded:
            indices.setdefault(item, index)
    if len(indices) < 8:
        return None
    matrix = vectors[list(indices.values())].astype(np.float32)
    norms = np.linalg.norm(matrix, axis=1)
    good = norms > 0
    if good.sum() < 8:
        return None
    centroid = (matrix[good][:8] / norms[good][:8, None]).mean(axis=0)
    return centroid / max(np.linalg.norm(centroid), 1e-12)


def study(raw, path, condition):
    vectors = np.memmap(path, dtype="int8", mode="r").reshape(-1, 128)
    rows = pl.scan_parquet(sorted((raw / "impressions").glob("part*.parquet"))).filter(condition)
    rows = rows.select("feed_id", "user_id", "history__item_id", "history__item_id__embedding_idx", "history__category_id").sort("feed_id").collect()
    seen, result = set(), []
    for _, user, items, ix, cat in rows.iter_rows():
        if user <= 0 or user in seen or len(items) < 113:
            continue
        if cat[0] <= 0 or cat[0] != cat[64] or items[0] <= 0 or items[64] <= 0 or items[0] == items[64]:
            continue
        if min(ix[0], ix[64]) < 0:
            continue
        allowed = set(items[1:49]).intersection(items[65:113]) | {items[0], items[64]}
        a = context(items[1:49], ix[1:49], allowed, vectors)
        b = context(items[65:113], ix[65:113], allowed, vectors)
        if a is None or b is None:
            continue
        targets = vectors[[ix[0], ix[64]]].astype(np.float32)
        norms = np.linalg.norm(targets, axis=1)
        if norms.min() == 0:
            continue
        targets /= norms[:, None]
        seen.add(user)
        result.append(float((a - b) @ (targets[0] - targets[1])))
    signs = np.sign(result)
    positives, ties = int((signs > 0).sum()), int((signs == 0).sum())
    outcome = binomtest(positives, len(signs) - ties)
    ci = outcome.proportion_ci(.95, method="wilson")
    return {"screened_feeds": rows.height, "paired_users": len(result), "correct": positives, "ties": ties,
            "accuracy": (positives + .5 * ties) / len(signs), "wilson_ci95_excluding_ties": [ci.low, ci.high],
            "p_two_sided": outcome.pvalue, "average_cosine_matching_margin": float(np.mean(result))}


if __name__ == "__main__":
    train = Path("/tmp/avito-ml-cup-2026/neural-raw/train")
    val = Path("/tmp/avito-model-plan/real_val")
    result = {"production": study(train, train / "item_embeddings/data.memmap", pl.col("feed_id") % 8 == 0),
              "late": study(val, val / "data.memmap", pl.col("timestamp") > LATE_AFTER)}
    (HERE / "within_user_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
