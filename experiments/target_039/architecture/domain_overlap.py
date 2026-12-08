"""Estimate how much production data overlaps the randomized ranking domain."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import lightgbm as lgb

PRODUCTION = Path("/tmp/avito-ml-cup-2026/neural-raw/train/impressions")
VALIDATION = Path("/tmp/avito-model-plan/real_val/impressions")
TEST = Path("/tmp/avito-ml-cup-2026/neural-raw/test/impressions")
FIT_END = 1790110848
TUNE_END = 1790233728


def summarize(files):
    first_16 = lambda name: pl.col(name).list.head(16)
    return (
        pl.scan_parquet(files)
        .select(
            "feed_id",
            "timestamp",
            pl.col("item_id").list.len().alias("candidate_count"),
            pl.col("category_id").list.n_unique().alias("category_count"),
            pl.col("history__item_id").list.len().alias("history_length"),
            first_16("history__item_id").list.n_unique().alias("history_recent_items"),
            first_16("history__category_id")
            .list.n_unique()
            .alias("history_recent_categories"),
            first_16("history__event_type")
            .list.n_unique()
            .alias("history_recent_types"),
            first_16("history__event_source")
            .list.n_unique()
            .alias("history_recent_sources"),
            pl.col("item_id__embedding_idx")
            .list.eval((pl.element() < 0).cast(pl.Float32))
            .list.mean()
            .alias("candidate_missing"),
            first_16("history__item_id__embedding_idx")
            .list.eval((pl.element() < 0).cast(pl.Float32))
            .list.mean()
            .alias("history_recent_missing"),
            pl.col("user_embedding")
            .list.eval(pl.element().cast(pl.Float32).pow(2))
            .list.mean()
            .alias("user_vector_energy"),
            *[
                expr.alias(f"{name}_{stat}")
                for name in ("f1", "f2", "f3", "f4", "f5")
                for stat, expr in (
                    ("mean", pl.col(name).list.mean()),
                    ("std", pl.col(name).list.std()),
                    ("max", pl.col(name).list.max()),
                )
            ],
        )
        .collect()
    )


def domain_metrics(probabilities):
    quantiles = [0.05, 0.25, 0.50, 0.75, 0.95]
    return {
        "feeds": len(probabilities),
        "relative_density_quantiles": (
            np.quantile(probabilities / (1 - probabilities), quantiles)
        ).tolist(),
        "fraction_predicted_randomized_at_equal_prior": float(
            (probabilities >= 0.5).mean()
        ),
    }


def fit_origin(production_fit, validation_fit, fields):
    matrix = pl.concat([production_fit, validation_fit]).select(fields).to_numpy()
    sizes = (len(production_fit), len(validation_fit))
    labels = np.repeat((0, 1), sizes)
    # Equal total mass for both sources so fitted odds represent their density ratio.
    weights = len(labels) / (2 * np.repeat(sizes, sizes))
    return lgb.train(
        {
            "objective": "binary",
            "learning_rate": 0.06,
            "num_leaves": 15,
            "min_data_in_leaf": 100,
            "num_threads": 3,
            "verbosity": -1,
            "seed": 666,
        },
        lgb.Dataset(matrix, label=labels, weight=weights, feature_name=fields),
        num_boost_round=150,
    )


def origin_probability(model, frame):
    return model.predict(frame.select(model.feature_name()).to_numpy(), num_threads=3)


def normalized_weight(probabilities):
    probabilities = np.clip(probabilities, 1e-8, 1 - 1e-8)
    return np.sqrt(np.clip(probabilities / (1 - probabilities), 0.1, 10)).astype(
        np.float32
    )


def fit_domain_classifier(
    production_fit, production_check, validation_fit, validation_check, test, fields
):
    model = fit_origin(production_fit, validation_fit, fields)
    prod, val, future = (
        origin_probability(model, frame)
        for frame in (production_check, validation_check, test)
    )
    ranks = pl.Series(np.r_[prod, val]).rank("average").to_numpy()
    score = (ranks[len(prod) :].sum() - len(val) * (len(val) + 1) / 2) / (
        len(prod) * len(val)
    )
    gain = dict(zip(fields, model.feature_importance(importance_type="gain").tolist()))
    ratio = np.clip(prod / (1 - prod), 0.1, 10)
    return {
        "domain_auc_production_vs_late": score,
        "production_held": domain_metrics(prod),
        "validation_late": domain_metrics(val),
        "test": domain_metrics(future),
        "production_effective_sample_fraction_clipped": float(
            ratio.mean() ** 2 / (ratio**2).mean()
        ),
        "feature_gain": gain,
    }


def main():
    files = sorted(PRODUCTION.glob("*.parquet"))
    production_fit = summarize(files[::2])
    production_check = summarize(files[1::2])
    validation = summarize(sorted(VALIDATION.glob("*.parquet")))
    validation_fit = validation.filter(pl.col("timestamp") <= FIT_END)
    validation_check = validation.filter(pl.col("timestamp") > TUNE_END)
    test = summarize(sorted(TEST.glob("*.parquet")))
    fields = [
        name for name in validation.columns if name not in ("feed_id", "timestamp")
    ]
    reduced = [
        name
        for name in fields
        if not name.startswith(("f1_", "f2_", "f3_", "f4_", "f5_"))
    ]
    summary = {
        "source_shard_count": len(files),
        "fit": {"production": len(production_fit), "randomized": len(validation_fit)},
        "all": fit_domain_classifier(
            production_fit,
            production_check,
            validation_fit,
            validation_check,
            test,
            fields,
        ),
        "structure_only": fit_domain_classifier(
            production_fit,
            production_check,
            validation_fit,
            validation_check,
            test,
            reduced,
        ),
    }
    Path(__file__).with_name("domain-overlap.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
