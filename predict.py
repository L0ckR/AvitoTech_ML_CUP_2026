"""Score the prepared test split with a saved model or ensemble."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from catboost import CatBoostClassifier, CatBoostRanker

from evaluate import write_submission
from item_priors import PRIOR_DEFAULTS, add_item_priors
from train import KEYS, percentiles, predict, split_files


def load_model(component, directory):
    kind = component["kind"]
    features = component["features"]
    if kind == "feature":
        if len(features) != 1:
            raise ValueError("A feature component requires one feature column")
        return None

    path = str(directory / component["model"])
    if kind == "lightgbm":
        model = lgb.Booster(model_file=path)
        model_features = model.feature_name()
    else:
        model_class = {"catboost_classifier": CatBoostClassifier, "catboost_ranker": CatBoostRanker}.get(kind)
        if model_class is None:
            raise ValueError(f"Unknown model kind {kind!r}")
        model = model_class().load_model(path)
        model_features = model.feature_names_
    if features != model_features:
        raise ValueError(f"Manifest feature order differs from the saved model in {path}")
    return model


def break_score_ties(predictions: pl.DataFrame, secondary: np.ndarray) -> pl.DataFrame:
    return (
        predictions.with_columns(pl.Series("secondary", secondary))
        .sort(["feed_id", "score", "secondary", "item_id"], descending=[False, False, False, True])
        .with_columns(pl.int_range(1, pl.len() + 1).over("feed_id").cast(pl.Float32).alias("score"))
        .drop("secondary")
    )


def run(data: Path, manifest: Path, output: Path, threads: int, break_ties: bool = False) -> None:
    recipe = json.loads(manifest.read_text())
    components = recipe["components"]
    score_type = recipe["score_type"]
    weights = np.array([entry["weight"] for entry in components], dtype=np.float64)
    if not np.isfinite(weights).all() or (weights <= 0).any() or not np.isclose(weights.sum(), 1):
        raise ValueError("Component weights must be positive, finite and sum to one")
    if score_type not in ("raw", "within_feed_percentile") or (score_type == "raw" and len(components) != 1):
        raise ValueError("Use raw for one component or within_feed_percentile for an ensemble")

    columns = dict.fromkeys(
        feature for entry in components for feature in entry["features"]
        if not entry.get("item_priors") or feature not in PRIOR_DEFAULTS
    )
    test = pl.read_parquet(split_files(data, "test"), columns=[*KEYS, *columns])
    scores = np.zeros(test.height, dtype=np.float32)
    secondary = None
    for entry, weight in zip(components, weights.tolist(), strict=True):
        model = load_model(entry, manifest.parent)
        frame = test
        if prior := entry.get("item_priors"):
            prior_features = [name for name in entry["features"] if name in PRIOR_DEFAULTS]
            table = pl.read_parquet(manifest.parent / prior, columns=["item_id", *prior_features])
            frame = add_item_priors(test.drop(prior_features, strict=False), table)
        result = predict(model, frame, entry["features"], threads)
        if not np.isfinite(result).all():
            raise ValueError(f"Nonfinite scores from {entry.get('model', entry['features'])}")
        if break_ties and secondary is None:
            secondary = result
        scores += weight * (percentiles(frame, result) if score_type == "within_feed_percentile" else result)

    output.parent.mkdir(parents=True, exist_ok=True)
    predictions = test.select(KEYS).with_columns(pl.Series("score", scores))
    if secondary is not None:
        predictions = break_score_ties(predictions, secondary)
    write_submission(predictions, data / "sample_submission.parquet", output)
    print(f"Wrote {predictions.height:,} scores for {predictions['feed_id'].n_unique():,} feeds to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory containing prepared test and sample submission")
    parser.add_argument("--manifest", type=Path, required=True, help="JSON recipe for saved model artifacts")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--break-ties", action="store_true", help="Rank tied scores by the first model, then item ID")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    run(args.data, args.manifest, args.output, args.threads, args.break_ties)
