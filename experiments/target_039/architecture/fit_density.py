"""Fit and freeze the origin classifier before the production weighting pilot."""

import argparse
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from domain_overlap import (
    FIT_END,
    PRODUCTION,
    TEST,
    TUNE_END,
    VALIDATION,
    domain_metrics,
    fit_origin,
    normalized_weight,
    origin_probability,
    summarize,
)

FOLDS = (4, 7)


def pilot_shard(filename):
    return int(filename.split("-")[1]) % 8 in FOLDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    files = [
        path
        for path in sorted(PRODUCTION.glob("*.parquet"))
        if not pilot_shard(path.name)
    ]
    train_paths, check_paths = files[::2], files[1::2]
    if len(train_paths) < 4 or len(check_paths) < 4:
        raise ValueError("Need disjoint origin fitting and check shards")
    production_fit = summarize(train_paths)
    production_check = summarize(check_paths)
    validation = summarize(sorted(VALIDATION.glob("*.parquet")))
    randomized_fit = validation.filter(pl.col("timestamp") <= FIT_END)
    randomized_check = validation.filter(pl.col("timestamp") > TUNE_END)
    fields = [
        name for name in validation.columns if name not in ("feed_id", "timestamp")
    ]
    model = fit_origin(production_fit, randomized_fit, fields)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "density.txt"
    checkpoint.write_text(model.model_to_string())
    restored = lgb.Booster(model_file=str(checkpoint))
    prod, late, test = (
        origin_probability(restored, frame)
        for frame in (
            production_check,
            randomized_check,
            summarize(sorted(TEST.glob("*.parquet"))),
        )
    )
    np.testing.assert_array_equal(prod, origin_probability(model, production_check))
    ranks = pl.Series(np.r_[prod, late]).rank("average").to_numpy()
    auc = (ranks[len(prod) :].sum() - len(late) * (len(late) + 1) / 2) / (
        len(prod) * len(late)
    )
    weights = normalized_weight(prod)
    result = {
        "model_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "production_fit_shards": [path.name for path in train_paths],
        "production_check_shards": [path.name for path in check_paths],
        "production_fit_feeds": len(production_fit),
        "randomized_fit_feeds": len(randomized_fit),
        "randomized_fit_timestamp_max": int(randomized_fit["timestamp"].max()),
        "domain_auc_on_disjoint_production_and_randomized": auc,
        "weights_effective_fraction_moderated": float(
            weights.mean() ** 2 / (weights**2).mean()
        ),
        "production_held": domain_metrics(prod),
        "validation_late": domain_metrics(late),
        "test": domain_metrics(test),
        "feature_order": fields,
    }
    (args.output / "density-fit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
