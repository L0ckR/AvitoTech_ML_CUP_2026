"""Fit an OOF category-prior residual while preserving r02 within-category ranks."""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize, minimize_scalar

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(ROOT / "experiments/neural_fulltrain_20261117"),
    str(ROOT / "experiments/neural_hypotheses_20261117"),
]
from compare import KEYS, SEEDS, ordinal, per_feed_ndcg
from joint_analysis import paired_statistics

DATA = Path("/tmp/avito-model-plan/real_val/impressions")
R02 = Path("/tmp/avito-fulltrain/results/train-r02")
OOF = Path("/tmp/avito-fulltrain/hypothesis-results/hypotheses-r02/h1")
FIT_END, TUNE_END = 1790110848, 1790233728
NUMERIC = [f"f{i}" for i in range(1, 6)]
HISTORY = ["history__category_id", "history__event_type"]


def candidate_frame():
    raw = (
        pl.scan_parquet(sorted(DATA.glob("*.parquet")))
        .select("feed_id", "timestamp", "user_id", "item_id", "target", "category_id", *NUMERIC, *HISTORY)
        .sort("feed_id")
        .collect()
    )
    fit_feeds = raw.filter(pl.col("timestamp") <= FIT_END)
    types = (
        fit_feeds[HISTORY[1]].explode().drop_nulls().value_counts(sort=True, name="count")
        .sort(["count", HISTORY[1]], descending=[True, False])
        .head(6)[HISTORY[1]].to_numpy()
    )
    candidates = raw.drop(*HISTORY).explode("item_id", "target", "category_id", *NUMERIC).sort(KEYS)
    is_fit = candidates["timestamp"].to_numpy() <= FIT_END
    feed, item = (candidates[k].to_numpy() for k in KEYS)
    rank_sum = np.zeros(len(candidates), dtype=np.float64)
    for seed in SEEDS:
        aligned = np.empty(len(candidates), dtype=np.float32)
        for paths, keep in (
            (OOF / f"oof_nn_seed-{seed}.parquet", is_fit),
            (R02 / f"seed-{seed}/validation_predictions.parquet", ~is_fit),
        ):
            source = pl.read_parquet(paths).sort(KEYS)
            cols = [*KEYS, "target"]
            if not candidates.select(cols).filter(keep).equals(source.select(cols)):
                raise ValueError(f"Candidate or target mismatch in {paths}")
            aligned[keep] = source["score"].to_numpy()
        rank_sum += ordinal(feed, item, aligned)
    r02 = ordinal(feed, item, rank_sum)
    archived = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(KEYS)
    if not np.array_equal(r02[~is_fit], archived["score"].to_numpy()):
        raise ValueError("Original r02 validation ranks were not reproduced")
    _, sizes = np.unique(feed, return_counts=True)
    percentile = (r02 - 0.5) / np.repeat(sizes, sizes)
    return raw, candidates, types, percentile, is_fit


def log_distribution(scores, starts, sizes):
    largest = np.maximum.reduceat(scores, starts)
    centered = scores - np.repeat(largest, sizes)
    logs = np.log(np.add.reduceat(np.exp(centered), starts))
    return centered - np.repeat(logs, sizes)


def group_arrays(index, target):
    _, starts, sizes = np.unique(index, return_index=True, return_counts=True)
    positives = np.add.reduceat(target, starts)
    return starts, sizes, target / np.repeat(np.maximum(positives, 1), sizes)


def temperature(feed, target, rank, fit):
    starts, sizes, labels = group_arrays(feed[fit], target[fit])

    def loss(t):
        return -np.dot(labels, log_distribution(t * rank[fit], starts, sizes)) / len(starts)

    result = minimize_scalar(loss, bounds=(0.5, 20), method="bounded")
    if not result.success:
        raise ValueError("Temperature calibration failed")
    return result.x


def history_features(raw, types):
    columns = ["feed_id", "category_id", "hist_total", "hist_last", "hist_count_8", "hist_count_32", "hist_reciprocal_recency"]
    columns.extend(f"hist_type_{code}" for code in types)
    records = []
    for feed, categories, history, events in raw.select("feed_id", "category_id", *HISTORY).iter_rows():
        categories = np.unique(categories)
        history = np.asarray(history, dtype=np.int32)
        events = np.asarray(events, dtype=np.int32)
        if len(history) != len(events):
            raise ValueError(f"Different historical list lengths in feed {feed}")
        n = len(history)
        counts = [
            np.bincount(history[:h], minlength=128)
            for h in (n, 8, 32)
        ]
        kind = [np.bincount(history[events == code], minlength=128) for code in types]
        recency = np.zeros(128, dtype=np.float64)
        np.maximum.at(recency, history, 1 / (np.arange(n) + 1))
        for cat in categories:
            records.append((
                feed, cat, counts[0][cat] / max(1, n), float(n > 0 and history[0] == cat),
                counts[1][cat] / max(1, min(n, 8)), counts[2][cat] / max(1, min(n, 32)),
                recency[cat], *(p[cat] / max(n, 1) for p in kind),
            ))
    return pl.DataFrame(records, schema=columns, orient="row").with_columns(
        pl.col("feed_id").cast(pl.Int32), pl.col("category_id").cast(pl.Int8)
    )


def build_groups(raw, candidates, types, ranking, logits):
    matched = candidates.with_columns(
        pl.Series("rank", ranking), pl.Series("exp_score", np.exp(logits)),
        *[(pl.col(k) - pl.col(k).mean().over("feed_id")).alias(k) for k in NUMERIC],
    )
    cats = ["feed_id", "category_id"]
    aggregations = [
        pl.len().alias("n_category"), pl.col("target").sum().alias("clicks"),
        pl.col("exp_score").sum().log().alias("base_mass"),
        pl.col("rank").max().alias("rank_max"), pl.col("rank").mean().alias("rank_mean"),
        pl.col("rank").std(ddof=0).alias("rank_std"),
        (pl.col("rank") > 0.9).mean().alias("rank_top_tenth"),
        pl.col("timestamp").first(), pl.col("user_id").first(),
    ]
    aggregations.extend(
        getattr(pl.col(k), stat)().alias(f"{k}_{stat}")
        for k in NUMERIC for stat in ("mean", "max")
    )
    groups = (
        matched.group_by(cats).agg(*aggregations)
        .with_columns(pl.col("n_category").sum().over("feed_id").alias("n_feed"))
        .with_columns(
            pl.col("n_category").log1p().alias("log_count"),
            (pl.col("n_category") / pl.col("n_feed")).alias("share_count"),
        )
        .join(history_features(raw, types), on=cats, validate="1:1")
        .sort(cats)
        .with_row_index("group_index")
    )
    membership = candidates.select(cats).with_row_index("row").join(
        groups.select(*cats, "group_index"), on=cats, how="left", validate="m:1"
    ).sort("row")
    if membership["group_index"].null_count():
        raise ValueError("Candidate lacks a category group")
    return groups, membership["group_index"].to_numpy()


def train_groups(groups, extras, is_fit):
    control = ["log_count", "share_count", "rank_max", "rank_mean", "rank_std", "rank_top_tenth", "base_mass"]
    columns = [*control, *extras]
    x = groups.select(columns).fill_nan(0).fill_null(0).to_numpy().astype(np.float64)
    if extras:
        ids = groups["category_id"].to_numpy()
        categories = np.unique(ids[is_fit])
        x = np.column_stack((x, ids[:, None] == categories))
        columns += [f"category={c}" for c in categories]
    xx = x[is_fit]
    scale = xx.std(axis=0).clip(min=0.05)
    x /= scale
    xx = x[is_fit]
    starts, sizes, target = group_arrays(
        groups["feed_id"].to_numpy()[is_fit], groups["clicks"].to_numpy()[is_fit]
    )
    labeled = np.repeat(np.add.reduceat(target, starts), sizes)
    offset = groups["base_mass"].to_numpy()[is_fit]
    penalty = 0.02

    def objective(beta):
        lp = log_distribution(offset + xx @ beta, starts, sizes)
        loss = -np.dot(target, lp) / len(starts) + penalty * (beta @ beta) / 2
        grad = xx.T @ (np.exp(lp) * labeled - target) / len(starts) + penalty * beta
        return loss, grad

    model = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not model.success:
        raise ValueError(str(model.message))
    return x @ model.x, {k: float(v) for k, v in zip(columns, model.x / scale)}


def main():
    raw, candidates, types, percentiles, is_fit = candidate_frame()
    feed, item, target = (candidates[key].to_numpy() for key in (*KEYS, "target"))
    temp = temperature(feed, target, percentiles, is_fit)
    logits = temp * percentiles
    groups, index = build_groups(raw, candidates, types, percentiles, logits)
    group_fit = groups["timestamp"].to_numpy() <= FIT_END
    extras = [
        name for name in groups.columns
        if name.startswith("hist_") or name.split("_")[0] in NUMERIC
    ]
    offsets = {"r02": np.zeros(len(groups))}
    coefficients = {}
    for name, features in (("category_rank_control", []), ("category_mass", extras)):
        offsets[name], coefficients[name] = train_groups(groups, features, group_fit)
    affected = np.flatnonzero(~is_fit)
    validation = raw.filter(pl.col("timestamp") > FIT_END).select("feed_id", "timestamp", "user_id")
    ids = validation["feed_id"].to_numpy()
    early = validation["timestamp"].to_numpy() <= TUNE_END
    user = validation["user_id"].to_numpy()
    clusters = np.where(user > 0, user, -ids.astype(np.int64) - 1)
    policies = pl.read_parquet(ROOT / "experiments/sid_next_item/segments/history-val.parquet").sort("feed_id")
    np.testing.assert_array_equal(policies["feed_id"].to_numpy(), ids)
    measures = {"incumbent": np.where(
        policies["slate_size"].is_between(51, 119), policies["deployment_behavioral"], policies["r02"]
    )}
    loss, first_category = {}, {}
    group_val = ~group_fit
    g_ids = groups["feed_id"].to_numpy()
    g_target = groups["clicks"].to_numpy()
    starts, sizes, labels = group_arrays(g_ids[group_val], g_target[group_val])
    g_base = groups["base_mass"].to_numpy()
    for name, offset in offsets.items():
        ranks = ordinal(feed[affected], item[affected], (logits + offset[index])[affected])
        current_ids, measures[name] = per_feed_ndcg(feed[affected], target[affected], ranks)
        np.testing.assert_array_equal(current_ids, ids)
        _, feed_sizes = np.unique(feed[affected], return_counts=True)
        predicted_top = (ranks == np.repeat(feed_sizes, feed_sizes))
        first_category[name] = g_target[index[affected][predicted_top]] > 0
        logp = log_distribution((g_base + offset)[group_val], starts, sizes)
        loss[name] = -np.add.reduceat(logp * labels, starts)
    np.testing.assert_allclose(measures["r02"], policies["r02"].to_numpy(), atol=1e-12, rtol=0)
    output = {"fit_feeds": int(raw["timestamp"].le(FIT_END).sum()), "temperature": temp,
              "event_types": types.tolist(), "coefficients": coefficients, "splits": {}}
    for split, mask in (("tune", early), ("late", ~early)):
        values = {"feeds": int(mask.sum()), "ndcg": {}, "category_cross_entropy": {}, "top_category_contains_positive": {}, "contrasts": {}}
        values["ndcg"] = {k: float(v[mask].mean()) for k, v in measures.items()}
        values["category_cross_entropy"] = {k: float(v[mask].mean()) for k, v in loss.items()}
        values["top_category_contains_positive"] = {k: float(v[mask].mean()) for k, v in first_category.items()}
        for control in ("r02", "incumbent", "category_rank_control"):
            values["contrasts"][control] = paired_statistics(
                (measures["category_mass"] - measures[control])[mask], clusters[mask]
            )
        output["splits"][split] = values
    (HERE / "results.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps(output["splits"]))


if __name__ == "__main__":
    main()
