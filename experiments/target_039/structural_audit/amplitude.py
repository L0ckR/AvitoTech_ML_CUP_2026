"""Predeclared amplitude audit. Eval candidates are never grouped by targets."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.target_039.retrieval import measure as common

IDX = "item_id__embedding_idx"
HIDX = "history__" + IDX
TYPE = "history__event_type"
CAT = "history__category_id"
FEATURES = tuple(f"feat_{i}" for i in range(10))


def feature_block():
    root = common.VAL
    source = (
        pl.scan_parquet(sorted((root / "impressions").glob("*.parquet")))
        .select(
            *common.KEYS, "timestamp", "user_id", "target", IDX,
            pl.col(HIDX, TYPE, CAT).list.head(128),
        )
        .sort("feed_id").collect()
    )
    embeddings = common.load_vectors(root)
    rows, affected = [], []
    rng = np.random.default_rng(733)
    for feed, _, _, _, _, ix, history, kind, category in source.iter_rows():
        x, h = np.asarray(ix, dtype=np.int64), np.asarray(history, dtype=np.int64)
        candidate = np.zeros((len(x), embeddings.shape[1]), dtype=np.float32)
        candidate[x >= 0] = embeddings[x[x >= 0]]
        raw = np.zeros((len(h), embeddings.shape[1]), dtype=np.float32)
        raw[h >= 0] = embeddings[h[h >= 0]]
        amp = np.linalg.norm(raw, axis=1)
        valid = amp > 0
        count = valid.sum()
        if not count:
            rows.append(np.zeros((len(candidate), len(FEATURES)), dtype=np.float32))
            affected.append((feed, False))
            continue

        age = np.arange(len(h))[valid]
        weights = np.exp2(-age.astype(np.float32) / 16)
        hvec = common.unit(raw[valid])
        cosine = common.unit(candidate) @ hvec.T
        nearest = cosine.argmax(1)
        recent = age < 8
        recent_features = (
            np.column_stack((cosine[:, recent].mean(1), cosine[:, recent].max(1)))
            if recent.any() else np.zeros((len(candidate), 2), dtype=np.float32)
        )
        block = np.column_stack([
            cosine @ weights / weights.sum(),
            cosine.max(1),
            recent_features,
        ])
        centered = np.clip((amp[valid] - 256) / .35, -4, 4)
        shuffled = centered.copy()
        categories, events = np.asarray(category)[valid], np.asarray(kind)[valid]
        _, strata = np.unique(np.column_stack((categories, events, age // 32)), axis=0, return_inverse=True)
        for code in np.unique(strata):
            mask = strata == code
            shuffled[mask] = rng.permutation(centered[mask])
        affected.append((feed, bool(np.any(shuffled != centered))))
        parts = [block]
        for values in (centered, shuffled):
            sgn = values - np.dot(values, weights) / weights.sum()
            absolute = np.abs(values)
            absolute -= np.dot(absolute, weights) / weights.sum()
            parts.append(np.column_stack([
                cosine @ (weights * sgn) / weights.sum(),
                cosine @ (weights * absolute) / weights.sum(),
                values[nearest],
            ]))
        values = np.column_stack(parts)
        values[x < 0] = 0
        rows.append(values)
    table = source.select(*common.KEYS, "timestamp", "user_id", "target").explode("item_id", "target")
    joined = table.with_columns(
        [pl.Series(name, values) for name, values in zip(FEATURES, np.concatenate(rows).T)]
    ).sort(common.KEYS)
    info = dict(affected)
    return joined, info


def evaluate(table, affected):
    fit = table.filter(pl.col("timestamp") <= common.FIT_END)
    val = table.filter(pl.col("timestamp") > common.FIT_END)
    xf, _, sf, nf = common.design(fit, True, FEATURES)
    xv, r02, start, _ = common.design(val, False, FEATURES)
    feed, item, y, time, user = (
        val[col].to_numpy() for col in (*common.KEYS, "target", "timestamp", "user_id")
    )
    checked = pl.read_parquet(common.R02 / "ensemble-validation.parquet").sort(common.KEYS)
    predictions = {"r02": common.ordinal(feed, item, r02)}
    np.testing.assert_array_equal(predictions["r02"], checked["score"])
    base = list(range(9))
    for arm, cols in (("cosine", base), ("amplitude", base + [9, 10, 11]),
                      ("shuffled_amplitude", base + [12, 13, 14])):
        w = common.fit_logit(xf[:, cols], sf, nf, fit["target"].to_numpy())
        predictions[arm] = common.ordinal(feed, item, xv[:, cols] @ w)
    metric = {name: common.per_feed_ndcg(feed, y, value)[1] for name, value in predictions.items()}
    flags = np.array([affected[f] for f in feed[start]])
    cases = time[start] <= common.TUNE_END
    users = np.where(user[start] > 0, user[start], -feed[start].astype(np.int64) - 1)
    report = {}
    for name, sample in (("early", cases), ("late", ~cases)):
        report[name] = {
            "changed_history_share": float(flags[sample].mean()),
            "metrics": {key: float(value[sample].mean()) for key, value in metric.items()},
            "comparisons": {
                key: common.paired_statistics(
                    (metric["amplitude"] - metric[key])[sample], users[sample]
                )
                for key in ("r02", "cosine", "shuffled_amplitude")
            },
        }
    return report


if __name__ == "__main__":
    results = evaluate(*feature_block())
    Path(__file__).with_name("amplitude-results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({name: r["metrics"] for name, r in results.items()}))
