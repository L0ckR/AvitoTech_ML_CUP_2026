"""Test whether a production nuisance model improves transfer to randomized ranking."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix, hstack

from measure import (
    DISTANCE, FIT_END, LENGTH, MAX_RAW, POSITION, SEED, TUNE_END,
    checked_sample, fit_logit, indicators, positions,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "neural_fulltrain_20261117"))
from compare import checked_scores, ordinal, paired_bootstrap, per_feed_ndcg

FIELDS = (
    *[f"f{i}" for i in range(1, 6)],
    *[f"f{i}_feed_rank" for i in range(1, 6)],
    *[f"f{i}_feed_diff" for i in range(1, 6)],
    "embedding_dot", "embedding_cosine", "embedding_cosine_feed_rank", "embedding_missing",
    "history_item_id_count", "history_item_id_recency",
    "history_category_id_count", "history_category_id_recency",
    "history_cosine_max", "history_cosine_mean", "feed_size", "feed_category_count",
)
KEYS = ["feed_id", "item_id"]
PRIOR_RIDGE = 0.003
SPLITS = {"tuning": True, "late": False}


def raw_numeric(frame):
    return np.nan_to_num(frame.select(pl.col(FIELDS).cast(pl.Float32)).to_numpy(order="c"),
                         nan=0.0, posinf=0.0, neginf=0.0)


def latent_design(frame, mu, scale):
    x = ((raw_numeric(frame) - mu) / scale).clip(-4, 4)
    category = frame["category_id"].to_numpy()
    return hstack((
        csr_matrix(x), csr_matrix(x[:, :8] ** 2), indicators(category, 128),
    ), format="csr")


def nuisance_design(frame):
    length, absolute, tail = positions(frame)
    position_width = len(POSITION) + 1
    tail_width = len(DISTANCE) + 1
    length_width = len(LENGTH) + 1
    raw_max = np.searchsorted(MAX_RAW, frame["max_pos"].to_numpy(), side="left")
    base = (
        indicators(length * position_width + absolute, length_width * position_width),
        indicators(length * tail_width + tail, length_width * tail_width),
    )
    return (*base, indicators(raw_max * tail_width + tail, (len(MAX_RAW) + 1) * tail_width))


def sample_source(raw, prepared):
    files = sorted(raw.glob("*.parquet"))
    if len(files) != 16:
        raise ValueError("Expected the 16 cached raw production shards")
    return pl.concat([
        checked_sample(
            file, prepared / file.name, (*KEYS, "category_id", "target", "pos", *FIELDS), modulus=16,
        )
        for index, file in enumerate(files) if index % 4 != 3
    ])


def score_validation(base, source_arms, adapted_arms, randomized, tune_mask):
    frame = randomized.with_columns(
        pl.col(KEYS).cast(pl.Int64), pl.col("target").cast(pl.Int8),
        pl.Series("tuning", tune_mask),
        *(pl.Series(f"source_{arm}", val) for arm, val in source_arms.items()),
        *(pl.Series(f"adapted_{arm}", val) for arm, val in adapted_arms.items()),
    ).select(*KEYS, "target", "tuning", "user_id", *[
        f"{kind}_{arm}" for kind in ("source", "adapted") for arm in ("control", "raw_end_mode")
    ]).sort(KEYS)
    r02 = checked_scores(base / "ensemble-validation.parquet", frame, labels=True)["score"].to_numpy()
    target = frame["target"].to_numpy()
    feed, item = (frame[name].to_numpy() for name in KEYS)
    per_feed, r02_ndcg = per_feed_ndcg(feed, target, r02)
    metadata = frame.select("feed_id", "user_id", "tuning").unique().sort("feed_id")
    if not np.array_equal(metadata["feed_id"], per_feed):
        raise ValueError("Validation metadata does not match whole randomized feeds")
    user_ids = np.where(metadata["user_id"] > 0, metadata["user_id"], -metadata["feed_id"] - 1)
    per = {"r02": r02_ndcg}
    for col in ("source_control", "source_raw_end_mode", "adapted_control", "adapted_raw_end_mode"):
        rank = ordinal(feed, item, frame[col].to_numpy())
        per[col] = per_feed_ndcg(feed, target, rank)[1]
        if col.startswith("adapted"):
            combined = ordinal(feed, item, 0.75 * r02 + 0.25 * rank)
            per[f"blend_{col}"] = per_feed_ndcg(feed, target, combined)[1]
    primary = ("adapted_control", "adapted_raw_end_mode")
    comparisons = (primary, ("source_control", "source_raw_end_mode"),
                   ("blend_adapted_control", "blend_adapted_raw_end_mode"),
                   ("r02", "blend_adapted_raw_end_mode"))
    results = {}
    for split, flag in SPLITS.items():
        mask = metadata["tuning"].to_numpy() == flag
        results[split] = {"mean_ndcg": {key: float(val[mask].mean()) for key, val in per.items()}}
        for reference, arm in comparisons:
            results[split][f"{arm}_vs_{reference}"] = paired_bootstrap(
                (per[arm] - per[reference])[mask], user_ids[mask], count=5000, seed=SEED,
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--r02", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("transfer-results.json"))
    args = parser.parse_args()
    production = sample_source(args.raw, args.prepared / "train")
    randomized = pl.read_parquet(sorted((args.prepared / "val").glob("*.parquet")),
        columns=[*KEYS, "category_id", "user_id", "timestamp", "target", *FIELDS])
    times = randomized["timestamp"].to_numpy()
    fit = times <= FIT_END
    tune = (times[~fit] <= TUNE_END)
    if (randomized.filter(fit)["feed_id"].n_unique(),
        randomized.filter(~fit)["feed_id"].n_unique()) != (7543, 6880):
        raise ValueError("Wrong fixed randomized split")
    n = raw_numeric(production)
    mu, scale = n.mean(0), n.std(0).clip(1e-4)
    del n
    source_latent = latent_design(production, mu, scale)
    source_y = production["target"].to_numpy()
    nuisance = nuisance_design(production)
    randomized_latent = latent_design(randomized, mu, scale)
    x_tune_test = randomized_latent[~fit]
    fit_label = randomized["target"].to_numpy()[fit]
    source_arms, adapted_arms = {}, {}
    for arm, fields in (("control", nuisance[:-1]), ("raw_end_mode", nuisance)):
        print(json.dumps({"fitting": arm}), flush=True)
        source_w, _ = fit_logit(hstack((source_latent, *fields), format="csr"), source_y)
        latent_prior = source_w[:source_latent.shape[1]]
        source_arms[arm] = x_tune_test @ latent_prior
        adapted_w, _ = fit_logit(randomized_latent[fit], fit_label, prior=latent_prior, ridge=PRIOR_RIDGE)
        adapted_arms[arm] = x_tune_test @ adapted_w
    results = {
        "source_train_sampled_occurrences": len(production),
        "source_train_shards": 12,
        "randomized_fit_feeds": 7543,
        "randomized_tuning_feeds": 2069, "randomized_late_feeds": 4811,
        "source_regularization": 1e-4, "transfer_regularization_to_source": PRIOR_RIDGE,
        "ranker_fields": FIELDS, "production_raw_max_cutoffs": MAX_RAW,
        "evaluation": score_validation(args.r02, source_arms, adapted_arms, randomized.filter(~fit), tune),
    }
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    for split, metrics in results["evaluation"].items():
        print(json.dumps({split: metrics}), flush=True)


if __name__ == "__main__":
    main()
