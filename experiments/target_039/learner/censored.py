"""Controlled production pairwise training probe on the 16 cached raw shards."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from fit import (
    FIT_END,
    KEYS,
    PREPARED,
    R02,
    TUNE_END,
    make_ranks,
    metric,
    paired_bootstrap,
    score_frame,
)

RAW = Path("/tmp/avito-ml-cup-2026/neural-raw/train/impressions")
WINDOW = 24
MAX_NEGATIVES = 4
SEED = 666
ROUNDS = (32, 64, 128, 192)
ARMS = ("uniform", "preceding")
ABSOLUTE_EXCLUSIONS = {"feed_id", "item_id", "pos", "target", "timestamp", "user_id"}


def pair_shard(raw, prepared, uniform_rng, preceding_rng):
    raw_columns = ("feed_id", "item_id", "pos", "target")
    original = (
        pl.scan_parquet(raw)
        .select(raw_columns)
        .explode("item_id", "pos", "target")
        .sort(KEYS)
        .collect()
    )
    frame = pl.read_parquet(prepared).sort(KEYS)
    if not original.equals(frame.select(raw_columns)):
        raise ValueError(
            f"Prepared feature rows do not match raw production keys/labels for {raw.name}"
        )
    positions = original["pos"].to_numpy().astype(np.int32)
    target = original["target"].to_numpy()
    feeds, starts = np.unique(original["feed_id"].to_numpy(), return_index=True)
    bounds = np.r_[starts, len(original)]
    pos_chunks = []
    negative_chunks = {arm: [] for arm in ARMS}
    weight_chunks = []
    eligible_feeds = 0
    for start, end in zip(bounds[:-1], bounds[1:]):
        local_pos = positions[start:end]
        local_y = target[start:end]
        positives = np.flatnonzero(local_y == 1)
        negatives = np.flatnonzero(local_y == 0)
        if not len(positives) or not len(negatives):
            continue
        count = 0
        for anchor in positives:
            gap = local_pos[anchor] - local_pos[negatives]
            pool = negatives[(gap >= 1) & (gap <= WINDOW)]
            if not len(pool):
                continue
            k = min(MAX_NEGATIVES, len(pool))
            pos_chunks.append(np.full(k, anchor + start, dtype=np.int32))
            negative_chunks["uniform"].append(
                uniform_rng.choice(negatives, size=k, replace=False).astype(np.int32)
                + start
            )
            negative_chunks["preceding"].append(
                preceding_rng.choice(pool, size=k, replace=False).astype(np.int32)
                + start
            )
            count += k
        if count:
            eligible_feeds += 1
            weight_chunks.append(np.full(count, 1.0 / count, dtype=np.float32))
    pos = np.concatenate(pos_chunks)
    neg = {arm: np.concatenate(chunks) for arm, chunks in negative_chunks.items()}
    weights = np.concatenate(weight_chunks)
    candidates = np.unique(np.concatenate([pos, *neg.values()]))
    mapped_pos = np.searchsorted(candidates, pos)
    mapped_neg = {
        arm: np.searchsorted(candidates, indices) for arm, indices in neg.items()
    }
    stats = {
        "shard": raw.name,
        "feeds": len(feeds),
        "eligible_feeds": eligible_feeds,
        "production_positives": int(target.sum()),
        "eligible_positives": len(np.unique(pos)),
        "candidates_in_union": len(candidates),
        "pairs_per_arm": len(pos),
        "uniform_in_preceding_window": int(
            (
                (positions[pos] - positions[neg["uniform"]] >= 1)
                & (positions[pos] - positions[neg["uniform"]] <= WINDOW)
            ).sum()
        ),
        "same_pair_across_arms": int((neg["uniform"] == neg["preceding"]).sum()),
        "positive_feed_total_weight": float(weights.astype(np.float64).sum()),
    }
    features = [name for name in frame.columns if name not in ABSOLUTE_EXCLUSIONS]
    common = frame.select(pl.col(features).cast(pl.Float32)).to_numpy(order="c")[
        candidates
    ]
    return common, features, mapped_pos, mapped_neg, weights, stats


def production():
    raw_parts = sorted(RAW.glob("*.parquet"))
    if len(raw_parts) != 16:
        raise ValueError(
            f"Expected the 16 staged production shards, found {len(raw_parts)}"
        )
    uniform = np.random.default_rng(SEED)
    preceding = np.random.default_rng(SEED + 1)
    matrices, all_pos, all_weight, reports = [], [], [], []
    all_neg = {arm: [] for arm in ARMS}
    offset = 0
    features = None
    for raw in raw_parts:
        matrix, layout, pos, neg, weights, stats = pair_shard(
            raw, PREPARED / "train" / raw.name, uniform, preceding
        )
        if features is not None and features != layout:
            raise ValueError(
                "Prepared production feature columns changed between shards"
            )
        features = layout
        matrices.append(matrix)
        all_pos.append(pos + offset)
        for arm in ARMS:
            all_neg[arm].append(neg[arm] + offset)
        all_weight.append(weights)
        offset += len(matrix)
        reports.append(stats)
        print(json.dumps({"stage": "sampled_pairs", **stats}), flush=True)
    pair_weights = np.concatenate(all_weight)
    pair_weights /= pair_weights.mean(dtype=np.float64)
    return (
        np.concatenate(matrices),
        features,
        np.concatenate(all_pos),
        {arm: np.concatenate(arrays) for arm, arrays in all_neg.items()},
        pair_weights,
        reports,
    )


def pairwise_objective(positive, negative, weights):
    def evaluate(scores, _):
        margin = scores[positive] - scores[negative]
        error = 1.0 / (1.0 + np.exp(np.clip(margin, -35, 35)))
        slope = weights * error
        curvature = slope * (1.0 - error)
        gradient = np.bincount(negative, slope, minlength=len(scores)) - np.bincount(
            positive, slope, minlength=len(scores)
        )
        hessian = np.bincount(negative, curvature, minlength=len(scores)) + np.bincount(
            positive, curvature, minlength=len(scores)
        )
        return gradient, hessian

    return evaluate


def score_features(frame, names):
    return frame.select(pl.col(names).cast(pl.Float32)).to_numpy(order="c")


def validation(names):
    raw = (
        pl.scan_parquet(sorted((PREPARED / "val").glob("*.parquet")))
        .filter(pl.col("timestamp") > FIT_END)
        .select(*KEYS, "target", "timestamp", "user_id", *names)
        .sort(KEYS)
        .collect()
    )
    slices = {
        "tune": raw.filter(pl.col("timestamp") <= TUNE_END),
        "late": raw.filter(pl.col("timestamp") > TUNE_END),
    }
    if [frame["feed_id"].n_unique() for frame in slices.values()] != [2069, 4811]:
        raise ValueError("Wrong randomized validation split")
    base = raw.with_columns(
        score_frame(R02 / "ensemble-validation.parquet", raw).alias("r02")
    )
    baseline = {
        "tune": base.filter(pl.col("timestamp") <= TUNE_END)["r02"].to_numpy(),
        "late": base.filter(pl.col("timestamp") > TUNE_END)["r02"].to_numpy(),
    }
    return slices, baseline


def score_model(frame, scores, base):
    rank = make_ranks(frame, scores)
    blend_rank = make_ranks(frame, 3.0 * base + rank)
    return {
        "standalone": metric(frame, rank),
        "quarter_model": metric(frame, blend_rank),
    }


def differences(candidate, reference, frame):
    who = frame.select("feed_id", "user_id").unique(subset="feed_id").sort("feed_id")
    feed_ids, users = who["feed_id"].to_numpy(), who["user_id"].to_numpy()
    clusters = np.where(users > 0, users, -feed_ids.astype(np.int64) - 1)
    return paired_bootstrap(candidate - reference, clusters)


def main(output, threads):
    output.mkdir(parents=True, exist_ok=True)
    x, features, positive, negatives, weights, reports = production()
    (output / "sampling.json").write_text(json.dumps(reports, indent=2) + "\n")
    assert (
        len(positive)
        == len(weights)
        == len(negatives["uniform"])
        == len(negatives["preceding"])
    )
    slices, baseline = validation(features)
    train = lgb.Dataset(
        x,
        label=np.zeros(len(x), dtype=np.float32),
        feature_name=features,
        categorical_feature=["category_id"],
        free_raw_data=False,
    )
    models = {}
    early = {}
    tune_x = score_features(slices["tune"], features)
    for arm, negative in negatives.items():
        params = dict(
            objective=pairwise_objective(positive, negative, weights),
            metric="None",
            learning_rate=0.045,
            num_leaves=31,
            min_data_in_leaf=300,
            lambda_l2=4,
            max_bin=63,
            force_col_wise=True,
            deterministic=True,
            seed=SEED,
            num_threads=threads,
            verbosity=-1,
        )
        model = lgb.train(params, train, num_boost_round=max(ROUNDS))
        models[arm] = model
        early[arm] = {}
        for round_count in ROUNDS:
            prediction = model.predict(
                tune_x, num_iteration=round_count, num_threads=threads
            )
            curve = score_model(slices["tune"], prediction, baseline["tune"])
            early[arm][round_count] = float(curve["standalone"].mean())
        print(
            json.dumps({"stage": "trained", "arm": arm, "tune_curve": early[arm]}),
            flush=True,
        )
    common_rounds = max(
        ROUNDS, key=lambda step: np.mean([early[arm][step] for arm in ARMS])
    )
    results = {}
    for split, frame in slices.items():
        scores = {}
        features_x = score_features(frame, features)
        for arm, model in models.items():
            prediction = model.predict(
                features_x, num_iteration=common_rounds, num_threads=threads
            )
            scores[arm] = score_model(frame, prediction, baseline[split])
        base = metric(frame, baseline[split])
        results[split] = {
            "ndcg_r02": float(base.mean()),
            "variants": {},
        }
        for variant in ("standalone", "quarter_model"):
            a, b = scores["uniform"][variant], scores["preceding"][variant]
            results[split]["variants"][variant] = {
                "ndcg_uniform": float(a.mean()),
                "ndcg_preceding": float(b.mean()),
                "preceding_vs_uniform": differences(b, a, frame),
                "uniform_vs_r02": differences(a, base, frame),
                "preceding_vs_r02": differences(b, base, frame),
            }
    report = {
        "matched_seed": SEED,
        "max_negatives_per_positive": MAX_NEGATIVES,
        "preceding_window": WINDOW,
        "fit_rows_in_union": len(x),
        "pairs_per_arm": len(positive),
        "features": features,
        "shards": reports,
        "rounds_trained_both": max(ROUNDS),
        "rounds_evaluated_both": common_rounds,
        "tuning_curves": early,
        "metrics": results,
    }
    (output / "censored-results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    main(args.output, args.threads)
