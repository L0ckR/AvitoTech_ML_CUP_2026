"""Compare adjacent-item and multi-item targets with the same historical query model."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from measure import (
    FIT_END,
    KEYS,
    R02,
    TRAIN,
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

IDX = "item_id__embedding_idx"
HIDX = f"history__{IDX}"
HIDS = "history__item_id"
HCATS = "history__category_id"
FIT_HISTORY_END = int(datetime(2026, 9, 17, tzinfo=timezone.utc).timestamp())
CHECK_HISTORY_START = int(datetime(2026, 9, 18, tzinfo=timezone.utc).timestamp())
WEIGHT = np.exp2(-np.arange(32, dtype=np.float32) / 8)
CATEGORIES = np.eye(64, dtype=np.float32)
NAME = ("static_cos", "static_cat", "single_cos", "single_cat", "set_cos", "set_cat")


def fill(rows, root, names):
    raw = load_vectors(root)
    indices = pl.concat([rows[n].explode().drop_nulls() for n in names])
    selected = indices.filter(indices >= 0).unique().sort().to_numpy()
    slots = np.full(len(raw) + 1, -1, dtype=np.int32)
    slots[selected] = np.arange(len(selected))
    values = np.zeros((len(selected) + 1, raw.shape[1]), dtype=np.float32)
    for start in range(0, len(selected), 65536):
        cur = slice(start, min(start + 65536, len(selected)))
        values[cur] = unit(raw[selected[cur]].astype(np.float32))
    return slots, values


def freq(category, weights):
    counts = np.bincount(category, weights=weights, minlength=64).astype(np.float32)
    return counts / max(float(counts.sum()), 1e-9)


def query(vectors, categories):
    weights = WEIGHT[: len(vectors)]
    short = unit((vectors[:8] * weights[:8, None]).sum(0))
    long = unit((vectors * weights[:, None]).sum(0))
    p = freq(categories, weights)
    return np.concatenate(([1], short, long, p)).astype(np.float32)


def examples():
    files = sorted((TRAIN / "impressions").glob("*.parquet"))
    source = (
        pl.scan_parquet(files)
        .select(
            "timestamp", "user_id", "feed_id", HIDS, pl.col(HIDX, HCATS).list.head(48)
        )
        .filter(pl.col("user_id") > 0)
        .sort("timestamp", "feed_id")
        .unique("user_id", keep="first", maintain_order=True)
        .collect()
    )
    slots, table = fill(source, TRAIN, (HIDX,))
    data, single, multi, stamp, users, lengths, different = [], [], [], [], [], [], []
    for time, user, _, raw_ids, ix, cats in source.iter_rows():
        categories = np.asarray(cats, dtype=np.int32)
        values = table[slots[np.asarray(ix, dtype=np.int32)]]
        recorded = np.any(values, 1)
        for cut in (8, 16):
            if recorded[cut : cut + 32].sum() < 2:
                continue
            seen = set(raw_ids[cut:])
            chosen = []
            for k in range(cut - 1, cut - 9, -1):
                key = raw_ids[k]
                if key > 0 and key not in seen and recorded[k] and categories[k] > 0:
                    chosen.append(k)
                    seen.add(key)
                    if len(chosen) == 4:
                        break
            if len(chosen) < 2:
                continue
            data.append(query(values[cut : cut + 32], categories[cut : cut + 32]))
            closest = chosen[0]
            single.append(np.r_[values[closest], CATEGORIES[categories[closest]]])
            p = freq(categories[chosen], np.ones(len(chosen)))
            multi.append(np.r_[values[chosen].mean(0), p])
            stamp.append(time)
            users.append(user)
            lengths.append(len(chosen))
            different.append(bool((p > 0).sum() > 1))
    arrays = {
        name: np.asarray(value)
        for name, value in zip(
            ("x", "single", "multi", "time", "users", "length", "mixed_sizes"),
            (data, single, multi, stamp, users, lengths, different),
        )
    }
    return arrays, int(source["timestamp"].max())


def probabilities(raw):
    raw = np.maximum(raw, 1e-6)
    return raw / raw.sum(axis=-1, keepdims=True)


def train():
    data, latest = examples()
    fit = data["time"] < FIT_HISTORY_END
    val = data["time"] >= CHECK_HISTORY_START
    if np.intersect1d(data["users"][fit], data["users"][val]).size:
        raise ValueError("History training and holdout share users")
    x = data["x"][fit].astype(np.float64)
    a = x.T @ x / len(x)
    reg = np.eye(x.shape[1]) * 0.003
    reg[0, 0] = 0
    models = {}
    for kind in ("single", "multi"):
        y = data[kind][fit]
        models[kind] = np.linalg.solve(a + reg, x.T @ y / len(x)).astype(np.float32)
    hold = data["x"][val]
    base = np.column_stack((hold[:, 129:257], hold[:, -64:]))
    out = {}
    for name, pred in (("static", base), *((k, hold @ w) for k, w in models.items())):
        codes = unit(pred[:, :128])
        p = probabilities(pred[:, 128:])
        out[name] = {}
        for kind in ("single", "multi"):
            true = data[kind][val]
            out[name][kind] = {
                "mean_target_cosine": float(
                    np.einsum("ij,ij->i", codes, unit(true[:, :128])).mean()
                ),
                "brier_category": float(((p - true[:, 128:]) ** 2).sum(1).mean()),
            }
    return (
        models,
        latest,
        {
            "fit_examples": int(fit.sum()),
            "holdout_examples": int(val.sum()),
            "fit_users": int(np.unique(data["users"][fit]).size),
            "holdout_users": int(np.unique(data["users"][val]).size),
            "heldout_average_distinct_targets": float(data["length"][val].mean()),
            "heldout_multiple_target_categories": float(
                data["mixed_sizes"][val].mean()
            ),
            "holdout_metrics": out,
        },
    )


def val_features(models, max_source_time):
    files = sorted((VAL / "impressions").glob("*.parquet"))
    source = (
        pl.scan_parquet(files)
        .select(
            *KEYS,
            "user_id",
            "timestamp",
            "target",
            "category_id",
            IDX,
            pl.col(HIDX, HCATS).list.head(32),
        )
        .sort("feed_id")
        .collect()
    )
    if source["timestamp"].min() <= max_source_time:
        raise ValueError("Future history source reached randomized waves")
    slots, vectors = fill(source, VAL, (IDX, HIDX))
    features = []
    for _, items, _, _, _, cat, idx, hist, history_categories in source.iter_rows():
        category = np.asarray(cat, dtype=np.int32)
        target = vectors[slots[np.asarray(idx, dtype=np.int32)]]
        history = vectors[slots[np.asarray(hist, dtype=np.int32)]]
        x = query(history, np.asarray(history_categories, dtype=np.int32))
        projections = [np.r_[x[129:257], x[-64:]], *(x @ w for w in models.values())]
        intensity = [
            col
            for pred in projections
            for col in (target @ unit(pred[:128]), probabilities(pred[128:])[category])
        ]
        features.append(np.column_stack(intensity))
    rows = source.select(*KEYS, "timestamp", "user_id", "target").explode(
        "item_id", "target"
    )
    return rows.with_columns(
        [
            pl.Series(name, feature)
            for name, feature in zip(NAME, np.concatenate(features).T)
        ]
    ).sort(KEYS)


def evaluate(features):
    fit = features.filter(pl.col("timestamp") <= FIT_END)
    val = features.filter(pl.col("timestamp") > FIT_END)
    xf, _, p, n = design(fit, True, NAME)
    xv, r02, starts, counts = design(val, False, NAME)
    feed, item, label, user, time = (
        val[col].to_numpy() for col in (*KEYS, "target", "user_id", "timestamp")
    )
    checked = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(KEYS)
    prediction = {"r02": ordinal(feed, item, r02)}
    np.testing.assert_array_equal(checked["score"], prediction["r02"])
    base = list(range(7))
    for name, cols in (
        ("static", base),
        ("single", base + [7, 8]),
        ("multi", base + [9, 10]),
    ):
        w = fit_logit(xf[:, cols], p, n, fit["target"].to_numpy())
        prediction[name] = ordinal(feed, item, xv[:, cols] @ w)
    for name, col in (("blend05_single", "single_cos"), ("blend05_multi", "set_cos")):
        score = val[col].to_numpy()
        rr = np.concatenate(
            [rankdata(score[s : s + n]) for s, n in zip(starts, counts)]
        )
        prediction[name] = ordinal(feed, item, 0.95 * r02 + 0.05 * rr)
    ndcg = {
        name: per_feed_ndcg(feed, label, rank)[1] for name, rank in prediction.items()
    }
    sample = time[starts] <= TUNE_END
    clusters = np.where(
        user[starts] > 0, user[starts], -feed[starts].astype(np.int64) - 1
    )
    tests = (
        ("multi", "r02"),
        ("single", "r02"),
        ("multi", "single"),
        ("multi", "static"),
        ("blend05_single", "r02"),
        ("blend05_multi", "r02"),
    )
    return {
        name: {
            "ndcg": {arm: float(v[use].mean()) for arm, v in ndcg.items()},
            "paired": {
                f"{a}_vs_{b}": paired_statistics(
                    (ndcg[a] - ndcg[b])[use], clusters[use]
                )
                for a, b in tests
            },
        }
        for name, use in (("early", sample), ("late", ~sample))
    }


if __name__ == "__main__":
    models, latest, details = train()
    print(json.dumps(details), flush=True)
    val = evaluate(val_features(models, latest))
    (HERE / "results.json").write_text(
        json.dumps({"train": details, "validation": val}, indent=2, allow_nan=False)
        + "\n"
    )
    print(json.dumps({name: data["ndcg"] for name, data in val.items()}), flush=True)
