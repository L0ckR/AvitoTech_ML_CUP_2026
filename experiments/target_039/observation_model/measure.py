"""Screen position-dependent label responsiveness with a randomized-only relevance anchor."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit
from scipy.sparse import csr_matrix, hstack

FIT_END = 1790110848
TUNE_END = 1790233728
SEED = 666
METADATA = ("feed_id", "user_id", "timestamp", "item_id", "target")
LENGTH = [30, 50, 80, 119, 179]
POSITION = [0, 2, 4, 9, 19, 39, 79, 159]
DISTANCE = [0, 1, 2, 3, 7, 15]
MAX_RAW = [9, 19, 29, 39, 49, 79, 119, 179, 239]
RIDGE = 0.0001
OCCURRENCE = ("feed_id", "item_id", "pos")


def prediction_quality(frame, score):
    from evaluate import ranking_metrics
    return ranking_metrics(frame["feed_id"], frame["target"], score)["ndcg"]


def randomized_teacher(paths):
    import lightgbm as lgb

    columns = pl.read_parquet_schema(paths[0]).names()
    fields = [name for name in columns if name not in METADATA]
    values = pl.read_parquet(paths, columns=[*METADATA, *fields])
    matrix = values.select(fields).to_numpy(order="c")
    timestamp = values["timestamp"].to_numpy()
    fit = timestamp <= FIT_END
    labels = values["target"].to_numpy()
    if values.filter(fit)["feed_id"].n_unique() != 7543 or "pos" in fields:
        raise ValueError("Teacher must fit the fixed randomized training split, without position")
    data = lgb.Dataset(matrix[fit], label=labels[fit])
    teacher = lgb.train(
        {
            "objective": "binary", "learning_rate": 0.05, "num_leaves": 31,
            "min_data_in_leaf": 256, "verbosity": -1, "num_threads": 4, "seed": SEED,
            "deterministic": True, "force_col_wise": True,
        }, data, num_boost_round=96,
    )
    score = teacher.predict(matrix, raw_score=True, num_threads=4)
    mean, scale = float(score[fit].mean()), float(score[fit].std())
    z = ((score - mean) / scale).clip(-4, 4)
    report = {
        "fields": fields, "mean": mean, "scale": scale, "fit_feeds": 7543,
        "tune_ndcg_full": prediction_quality(values.filter((FIT_END < timestamp) & (timestamp <= TUNE_END)), score[(FIT_END < timestamp) & (timestamp <= TUNE_END)]),
        "late_ndcg_full": prediction_quality(values.filter(timestamp > TUNE_END), score[timestamp > TUNE_END]),
    }
    return teacher, values.select(*METADATA, "category_id", "feed_size").with_columns(
        pl.Series("score", z)
    ), mean, scale, report


def load_production(raw, prepared, teacher, report, mean, scale):
    paths = sorted(raw.glob("*.parquet"))
    if len(paths) != 16:
        raise ValueError("Expected the original 16 raw production shards")
    fields = report["fields"]
    frames, coverage = [], []
    for index, raw_path in enumerate(paths):
        feature_path = prepared / raw_path.name
        original = pl.scan_parquet(raw_path).select(
            "feed_id", pl.col("target").list.sum().alias("clicks"),
            pl.col("item_id").list.len().alias("count"),
        ).collect()
        data = checked_sample(raw_path, feature_path, (*METADATA, *fields, "pos"), modulus=8)
        score = teacher.predict(data.select(fields).to_numpy(order="c"), raw_score=True, num_threads=4)
        data = data.select(*METADATA, "category_id", "feed_size", "pos", "max_pos").with_columns(
            pl.Series("score", ((score - mean) / scale).clip(-4, 4)),
            pl.lit(index % 4 == 3).alias("holdout"),
        )
        frames.append(data)
        coverage.append({
            "shard": raw_path.name, "holdout": index % 4 == 3, "rows": int(original["count"].sum()),
            "feeds": len(original), "selected_rows": len(data), "positives": int(original["clicks"].sum()),
            "zero_positive_feeds": int((original["clicks"] == 0).sum()),
        })
    return pl.concat(frames), coverage


def checked_sample(raw_path, feature_path, columns, modulus):
    select = pl.struct(OCCURRENCE).hash(seed=SEED) % modulus == 0
    expected = (
        pl.scan_parquet(raw_path).select(*OCCURRENCE, "target").explode("item_id", "pos", "target")
        .filter(select).sort(OCCURRENCE).collect()
    )
    observed = (
        pl.scan_parquet(feature_path).select(columns)
        .with_columns(pl.col("pos").max().over("feed_id").alias("max_pos"))
        .filter(select).collect()
    )
    keys = observed.select(*OCCURRENCE, "target").sort(OCCURRENCE)
    if not len(expected) or not expected.equals(keys) or keys.select(pl.struct(OCCURRENCE).n_unique()).item() != len(keys):
        raise ValueError(f"Sampled production rows or labels differ for {raw_path.name}")
    return observed


def positions(frame):
    length = frame["feed_size"].to_numpy().astype(np.int64)
    slot = frame["pos"].to_numpy().astype(np.int64)
    distance = frame["max_pos"].to_numpy().astype(np.int64) - slot
    return tuple(
        np.searchsorted(edges, values, side="left") for edges, values in (
            (LENGTH, length), (POSITION, slot), (DISTANCE, distance),
        )
    )


def indicators(index, width, values=None):
    if values is None:
        values = np.ones(len(index), dtype=np.float32)
    offsets = np.arange(len(index) + 1, dtype=np.int32)
    return csr_matrix((values, index.astype(np.int32), offsets), shape=(len(index), width))


def design(frame):
    z = frame["score"].to_numpy()
    length, abs_pos, tail = positions(frame)
    absolute_width = len(POSITION) + 1
    tail_width = len(DISTANCE) + 1
    length_width = len(LENGTH) + 1
    category = frame["category_id"].to_numpy().astype(np.int32)
    if category.min() < 0 or category.max() >= 128:
        raise ValueError("Unexpected category code")
    common = (
        csr_matrix(np.column_stack((z, z * z, z * z * z)).astype(np.float32)),
        indicators(length * absolute_width + abs_pos, length_width * absolute_width),
        indicators(length * tail_width + tail, length_width * tail_width),
        indicators(category, 128),
    )
    raw_max = np.searchsorted(MAX_RAW, frame["max_pos"].to_numpy(), side="left")
    end_mode = (raw_max >= 3).astype(np.int32) * tail_width + tail
    raw_interaction = indicators(raw_max * tail_width + tail, (len(MAX_RAW) + 1) * tail_width)
    slopes = (indicators(abs_pos, absolute_width, z), indicators(end_mode, 2 * tail_width, z))
    return (
        hstack(common, format="csr"), hstack((*common, raw_interaction), format="csr"),
        hstack((*common, raw_interaction, *slopes), format="csr"),
    )


def paired_delta(frame, deltas):
    group = np.where(frame["user_id"].to_numpy() > 0, frame["user_id"].to_numpy(), -1 - frame["feed_id"].to_numpy())
    units = np.unique(group, return_inverse=True)[1]
    totals = np.bincount(units, weights=deltas)
    counts = np.bincount(units)
    means = np.empty(1000)
    rng = np.random.default_rng(SEED)
    for index in range(len(means)):
        sampled = rng.integers(0, len(totals), len(totals))
        means[index] = totals[sampled].sum() / counts[sampled].sum()
    return {"delta_loss_per_candidate": float(deltas.mean()), "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
            "candidate_rows": len(frame), "user_clusters": len(totals)}


def fit_logit(design, targets, *, prior=None, ridge=RIDGE):
    size = len(targets)
    prior = np.zeros(design.shape[1]) if prior is None else prior

    def objective(x):
        weights, bias = x[:-1], x[-1]
        displacement = weights - prior
        score = design @ weights + bias
        loss = (np.logaddexp(0, score) - targets * score).mean()
        residual = (expit(score) - targets) / size
        return loss + 0.5 * ridge * (displacement @ displacement), np.r_[
            design.T @ residual + ridge * displacement, residual.sum(),
        ]

    prevalence = targets.mean()
    initial = np.r_[prior, np.log(prevalence / (1 - prevalence))]
    result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                      options={"maxiter": 420, "ftol": 1e-10, "gtol": 1e-7})
    if not result.success and float(np.abs(result.jac).max()) > 2e-5:
        raise RuntimeError(f"Position diagnostic calibration failed: {result.message}, gradient {float(np.abs(result.jac).max()):g}")
    return result.x[:-1], result.x[-1]


def train_comparison(train, holdout):
    y = train["target"].to_numpy()
    y_test = holdout["target"].to_numpy()
    p = []
    params = []
    for source, held in zip(design(train), design(holdout)):
        weights, bias = fit_logit(source, y)
        logits = held @ weights + bias
        log_loss = np.logaddexp(0, logits) - y_test * logits
        p.append(log_loss)
        params.append(weights.tolist())
    results = {
        "raw_end_mode_vs_control": paired_delta(holdout, p[1] - p[0]),
        "score_interaction_vs_same_end_mode": paired_delta(holdout, p[2] - p[1]),
        "losses": dict(zip(("control", "raw_end_mode", "score_interaction"), (float(loss.mean()) for loss in p))),
    }
    positions_width = len(POSITION) + 1
    distances_width = len(DISTANCE) + 1
    results["absolute_position_score_interaction"] = params[2][-(positions_width + distances_width * 2):-distances_width * 2]
    results["tail_score_interaction_below_30"] = params[2][-distances_width * 2:-distances_width]
    results["tail_score_interaction_from_30"] = params[2][-distances_width:]
    return results


def by_position(frame):
    score = frame["score"].to_numpy()
    _, pos, terminal = positions(frame)
    target = frame["target"].to_numpy()
    result = []
    for kind, group in (("absolute", pos), ("end", terminal)):
        for bucket in np.unique(group):
            mask = group == bucket
            s, y = score[mask], target[mask]
            low, high = s <= -0.5, s >= 0.5
            weights, _ = fit_logit(s[:, None], y)
            result.append({
                "group": kind, "bucket": int(bucket), "rows": len(s), "ctr": float(y.mean()),
                "low_rows": int(low.sum()), "high_rows": int(high.sum()),
                "ctr_low": float(y[low].mean()), "ctr_high": float(y[high].mean()),
                "teacher_mean": float(s.mean()), "teacher_unadjusted_log_odds_slope": float(weights[0]),
            })
    return result


def randomized_pseudo_position(frame):
    # The organizer did not release original positions for randomized feeds.
    # Row offsets after an independent sort can supply a negative-control exposure field.
    order = pl.struct("feed_id", "item_id").hash(seed=SEED + 11)
    return (
        frame.sort("feed_id", order).with_columns(
            (pl.col("item_id").cum_count().over("feed_id") - 1).alias("pos"),
            (pl.col("feed_size") - 1).alias("max_pos"),
        )
    )


def repeat_audit(raw):
    rows = (
        pl.scan_parquet(sorted(raw.glob("*.parquet")))
        .select("user_id", "feed_id", "timestamp", "item_id", "pos", "target")
        .filter(pl.col("user_id") > 0)
        .explode("item_id", "pos", "target")
        .group_by("user_id", "item_id")
        .agg(
            pl.len().alias("rows"), pl.col("feed_id").n_unique().alias("feeds"),
            pl.col("target").sum().alias("positives"), pl.col("pos").n_unique().alias("positions"),
            (pl.col("timestamp").max() - pl.col("timestamp").min()).alias("elapsed"),
        )
        .filter(pl.col("feeds") > 1)
        .collect()
    )
    informative = (rows["positions"] > 1) & (rows["positives"] > 0) & (rows["positives"] < rows["rows"])
    return {
        "repeated_user_item_pairs": len(rows), "rows": int(rows["rows"].sum()),
        "variable_position": int((rows["positions"] > 1).sum()),
        "variable_position_and_target": int(informative.sum()),
        "pairs_within_day_variable_position_and_target": int((informative & (rows["elapsed"] <= 86_400)).sum()),
        "median_time_between_first_and_last_seconds": float(rows["elapsed"].median()),
    }


def tail_audit(raw):
    parts = sorted(raw.glob("*.parquet"))
    raw_feeds = pl.concat([
        pl.scan_parquet(part).select("feed_id", "timestamp", "pos", "target")
        .with_columns(pl.lit(index % 4 == 3).alias("holdout"), pl.lit(index).alias("shard"))
        for index, part in enumerate(parts)
    ]).with_columns(
        pl.col("pos").list.max().alias("max_pos"),
        pl.col("pos").list.len().alias("size"),
        pl.col("target").list.sum().alias("positives"),
    ).collect()
    time_edges = np.quantile(raw_feeds["timestamp"], [0.25, 0.5, 0.75]).astype(np.int64)
    raw_feeds = raw_feeds.with_columns(
        pl.Series("timestamp_quartile", np.searchsorted(time_edges, raw_feeds["timestamp"], side="left"))
    )
    last = raw_feeds.explode("pos", "target").with_columns(
        (pl.col("max_pos") - pl.col("pos")).alias("distance"),
        (pl.col("max_pos") // 10 * 10).alias("max_pos_begins"),
        (pl.col("max_pos") < 30).alias("max_pos_below_30"),
    ).filter(pl.col("distance") <= 6)
    scope = ((pl.col("max_pos_below_30") & (pl.col("distance") == 2))
             | (~pl.col("max_pos_below_30") & (pl.col("distance") == 0)))
    spike = last.filter(scope)
    stability = last.filter(pl.col("distance").is_in([0, 2])).group_by(
        "holdout", "timestamp_quartile", "max_pos_below_30", "distance",
    ).agg(
        pl.len().alias("candidates"), pl.col("target").sum().alias("positives"),
        pl.col("target").mean().alias("rate"),
    ).sort("holdout", "timestamp_quartile", "max_pos_below_30", "distance")
    cut_stability = last.filter(pl.col("distance").is_in([0, 2]) & pl.col("max_pos").is_between(25, 40)).group_by(
        "holdout", "max_pos", "distance",
    ).agg(pl.len().alias("candidates"), pl.col("target").mean().alias("rate")).sort(
        "holdout", "max_pos", "distance"
    )
    heldout_spike_mass = spike.filter(pl.col("holdout"))["target"].sum()
    heldout_total = raw_feeds.filter(pl.col("holdout"))["positives"].sum()
    return {
        "rows": int(raw_feeds["size"].sum()), "feeds": len(raw_feeds),
        "multi_positive_feeds": int((raw_feeds["positives"] > 1).sum()),
        "feeds_with_position_gaps": int((raw_feeds["max_pos"] != raw_feeds["size"] - 1).sum()),
        "total_positive_targets": int(raw_feeds["positives"].sum()),
        "positive_targets_at_regime_specific_spike": int(spike["target"].sum()),
        "candidate_rows_at_regime_specific_spike": len(spike),
        "heldout_positive_targets_at_regime_specific_spike": int(heldout_spike_mass),
        "heldout_positive_targets": int(heldout_total),
        "timestamp_quartiles_upper_inclusive": time_edges.tolist(),
        "timestamp_stability": stability.to_dicts(),
        "near_cutoff_stability": cut_stability.to_dicts(),
        "bucket_rates": last.group_by("holdout", "max_pos_begins", "distance").agg(
            pl.len().alias("candidates"), pl.col("target").sum().alias("positives"),
            pl.col("target").mean().alias("rate"),
        ).sort("holdout", "max_pos_begins", "distance").to_dicts(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("results.json"))
    args = parser.parse_args()
    teacher, random, mean, scale, teacher_report = randomized_teacher(sorted((args.prepared / "val").glob("*.parquet")))
    production, coverage = load_production(args.raw, args.prepared / "train", teacher, teacher_report, mean, scale)
    train, holdout = production.filter(~pl.col("holdout")), production.filter(pl.col("holdout"))
    pseudo = randomized_pseudo_position(random)
    report = {
        "teacher": teacher_report, "production_shards": coverage,
        "production_comparison": train_comparison(train, holdout),
        "randomized_hashed_position_negative_control": train_comparison(
            pseudo.filter(pl.col("timestamp") <= FIT_END), pseudo.filter(pl.col("timestamp") > TUNE_END),
        ),
        "heldout_production_buckets": by_position(holdout),
        "repeat_audit": repeat_audit(args.raw),
        "raw_production_tail_audit": tail_audit(args.raw),
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for key in ("production_comparison", "randomized_hashed_position_negative_control", "repeat_audit"):
        print(json.dumps({key: report[key]}), flush=True)


if __name__ == "__main__":
    main()
