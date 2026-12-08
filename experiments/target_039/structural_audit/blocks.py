"""Paired OOF audit of distant, non-duplicated history item evidence."""

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from experiments.target_039.retrieval import measure as common

IDX = "item_id__embedding_idx"
HIST = ("history__item_id", "history__category_id", f"history__{IDX}")
NUM = (
    "recent_avg", "recent_max", "recent_same_max", "recent_same_count",
    "old_same_count", "old_count", "blocks",
    "second_block", "older_average_blocks", "old_same_max",
    "placebo_second_block", "placebo_older_average_blocks", "placebo_old_same_max",
)


def normalize(vectors):
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True).clip(min=1e-8)


def aggregate(affinity, category_match, age):
    recent, old = age < 64, age >= 64
    if recent.any():
        weights = np.exp2(-age[recent] / 16)
        recent_average = affinity[:, recent] @ weights / weights.sum()
        recent_max = affinity[:, recent].max(1)
    else:
        recent_average = recent_max = np.zeros(len(affinity), dtype=np.float32)
    recent_match = category_match & recent
    older_match = category_match & old
    recent_count = recent_match.sum(1)
    older_count = older_match.sum(1)
    recent_same_max = np.where(
        recent_count > 0, np.where(recent_match, affinity, -2).max(1), recent_max
    )
    block_ids = age // 64
    present = np.unique(block_ids)
    base = np.column_stack([
        recent_average, recent_max, recent_same_max, recent_count, older_count,
        np.full(len(affinity), old.sum()), np.full(len(affinity), len(present)),
    ])
    return base, present, block_ids, older_match, older_count


def older_features(affinity, present, block_ids, older_match, older_count, baseline):
    maxima = np.column_stack([
        affinity[:, block_ids == code].max(1) for code in present
    ])
    valid = len(present) >= 2
    second = np.partition(maxima, -2, axis=1)[:, -2] if valid else baseline[:, 1]
    old = present > 0
    mean_old = maxima[:, old].mean(1) if old.any() else baseline[:, 1]
    same_old = np.where(
        older_count > 0, np.where(older_match, affinity, -2).max(1), baseline[:, 2]
    )
    return np.column_stack([second, mean_old, same_old])


def audit_features():
    root = common.VAL
    raw = (
        pl.scan_parquet(sorted((root / "impressions").glob("*.parquet"))).select(
            *common.KEYS, "timestamp", "user_id", "target", "category_id", IDX, *HIST
        ).sort("feed_id").collect()
    )
    vectors = common.load_vectors(root)
    rng = np.random.default_rng(1337)
    rows, metadata = [], []
    for feed, ids, _, _, _, cat, idx, hist_id, history_cat, history_idx in raw.iter_rows():
        v = np.asarray(history_idx, dtype=np.int64)
        has = (np.asarray(hist_id) > 0) & (v >= 0)
        positions = np.flatnonzero(has)
        original = vectors[v[positions]].astype(np.float32)
        positions, original = positions[np.any(original, 1)], original[np.any(original, 1)]
        _, first = np.unique(np.asarray(hist_id)[positions], return_index=True)
        first.sort()
        age = positions[first]
        if not len(age):
            metadata.append((feed, False, False))
            rows.append(np.zeros((len(ids), len(NUM)), dtype=np.float32))
            continue
        history = normalize(original[first])
        old = np.flatnonzero(age >= 64)
        xi = np.asarray(idx, dtype=np.int64)
        candidate = np.zeros((len(ids), history.shape[1]), dtype=np.float32)
        candidate[xi >= 0] = vectors[xi[xi >= 0]]
        c = np.asarray(cat)
        category_match = (c[:, None] == np.asarray(history_cat)[age]) & (c[:, None] > 0)
        similarity = normalize(candidate) @ history.T
        base, present, block_ids, matched, count = aggregate(similarity, category_match, age)
        real = older_features(similarity, present, block_ids, matched, count, base)
        permutation = rng.permutation(old)
        placebo_similarity = similarity.copy()
        placebo_similarity[:, old] = similarity[:, permutation]
        fake = older_features(placebo_similarity, present, block_ids, matched, count, base)
        features = np.column_stack([base, real, fake])
        features[xi < 0] = 0
        metadata.append((feed, bool(len(old)), bool(np.any(np.abs(real - fake) > 1e-7))))
        rows.append(features)
    info = pl.DataFrame(metadata, schema=("feed_id", "has_old", "placebo_changes"), orient="row")
    source = raw.select(*common.KEYS, "timestamp", "user_id", "target").explode("item_id", "target")
    table = source.with_columns(
        [pl.Series(name, data) for name, data in zip(NUM, np.concatenate(rows).T)]
    ).sort(common.KEYS)
    return table, info


def fit_residual(x, offset, start, length, target):
    groups = np.repeat(np.arange(len(start)), length)
    positive_count = np.add.reduceat(target, start)
    weights = (positive_count > 0) / (positive_count > 0).sum()
    centered_targets = target / np.maximum(positive_count[groups], 1)
    scale = .001

    def objective(theta):
        z = offset + x @ theta
        z = z - np.maximum.reduceat(z, start)[groups]
        p = np.exp(z)
        denom = np.add.reduceat(p, start)
        loss = np.dot(weights, np.log(denom) - np.add.reduceat(z * centered_targets, start))
        derivative = (p / denom[groups] - centered_targets) * weights[groups]
        grad = x.T @ derivative
        return loss + .5 * scale * np.sum(theta ** 2), grad + scale * theta

    result = minimize(objective, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True)
    if not result.success:
        raise ValueError("Residual fitting did not finish")
    return result.x


def measure(frame, metadata):
    fit = frame.filter(pl.col("timestamp") <= common.FIT_END)
    eval_frame = frame.filter(pl.col("timestamp") > common.FIT_END)
    xf, _, sf, nf = common.design(fit, True, NUM)
    xv, raw_rank, start, count = common.design(eval_frame, False, NUM)
    feed, item, user, ts, label = (
        eval_frame[col].to_numpy()
        for col in (*common.KEYS, "user_id", "timestamp", "target")
    )
    ref = pl.read_parquet(common.R02 / "ensemble-validation.parquet").sort(common.KEYS)
    rank = {"r02": common.ordinal(feed, item, raw_rank)}
    np.testing.assert_array_equal(rank["r02"], ref["score"])
    baseline = list(range(5, 12))
    for name, selected in (("recent", baseline), ("distant", baseline + [12, 13, 14]),
                           ("permuted", baseline + [15, 16, 17])):
        weights = fit_residual(xf[:, selected], xf[:, 0], sf, nf, fit["target"].to_numpy())
        rank[name] = common.ordinal(feed, item, xv[:, 0] + xv[:, selected] @ weights)
    scores = {name: common.per_feed_ndcg(feed, label, pred)[1] for name, pred in rank.items()}
    ids = pl.DataFrame({"feed_id": feed[start]}).join(
        metadata, on="feed_id", how="left", validate="1:1", maintain_order="left"
    )
    short = count <= 50
    early = ts[start] <= common.TUNE_END
    clusters = np.where(user[start] > 0, user[start], -feed[start].astype(np.int64) - 1)
    results = {}
    for name, split in (("early", early), ("late", ~early)):
        results[name] = {
            "feeds": int(split.sum()),
            "distant_coverage": float(ids["has_old"].to_numpy()[split].mean()),
            "placebo_changed_coverage": float(ids["placebo_changes"].to_numpy()[split].mean()),
            "ndcg": {key: float(v[split].mean()) for key, v in scores.items()},
            "comparisons": {
                key: common.paired_statistics(
                    (scores["distant"] - scores[key])[split], clusters[split]
                )
                for key in ("r02", "recent", "permuted")
            },
            "short_feeds": {
                key: common.paired_statistics(
                    (scores["distant"] - scores[key])[split & short], clusters[split & short]
                )
                for key in ("r02", "recent", "permuted")
            },
        }
    return results


if __name__ == "__main__":
    results = measure(*audit_features())
    Path(__file__).with_name("blocks-results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({name: row["ndcg"] for name, row in results.items()}))
