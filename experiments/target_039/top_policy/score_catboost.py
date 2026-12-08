"""Score held-out short feeds using the immutable CatBoost of the H1 OOF family."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from catboost import CatBoostClassifier, Pool

from experiments.neural_fulltrain_20261117.compare import digest
from item_priors import add_item_priors

ROOT = Path(__file__).resolve().parents[3]
PREPARED = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features/val")
H1 = Path("/tmp/avito-fulltrain/hypothesis-results/hypotheses-r02/h1/run.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model_path = ROOT / "solution/catboost.cbm"
    if digest(model_path) != json.loads(H1.read_text())["tree_model_hashes"][model_path.name]:
        raise ValueError("Local CatBoost differs from the archived OOF model family")
    classifier = CatBoostClassifier().load_model(str(model_path))
    fields = classifier.feature_names_
    frame = (
        pl.scan_parquet(sorted(PREPARED.glob("*.parquet")))
        .filter((pl.col("feed_size") <= 50) & (pl.col("timestamp") > 1790110848))
        .collect()
    )
    data = add_item_priors(frame, pl.read_parquet(ROOT / "solution/item_priors.parquet"))
    score = classifier.predict(Pool(data.select(fields), cat_features=["category_id"], thread_count=4),
                               prediction_type="RawFormulaVal", thread_count=4)
    if not np.isfinite(score).all():
        raise ValueError("Invalid CatBoost holdout scores")
    data.select("feed_id", "item_id", "target").with_columns(pl.Series("score", score.astype(np.float32))).write_parquet(
        args.output, compression="zstd"
    )


if __name__ == "__main__":
    main()
