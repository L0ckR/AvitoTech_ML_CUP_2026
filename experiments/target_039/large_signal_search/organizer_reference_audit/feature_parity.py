"""Apply the published raw feature extractor to the archived 16-shard CatBoost model."""

import json
from pathlib import Path
import sys

import numpy as np
import polars as pl
from catboost import CatBoostRanker

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-reference-audit")
OLD = Path("/tmp/avito-ml-cup-2026/main-train-r01")
sys.path.insert(0, "/tmp/avito-ml-cup-2026/baseline")
from catboost_baseline import candidate_dataset, predict_scores


def main():
    model = CatBoostRanker().load_model(str(OLD / "baseline.cbm"))
    raw = candidate_dataset(WORK / "data" / "test").collect(streaming=True)
    scores = predict_scores(raw, model)
    key = ["feed_id", "item_id"]
    saved = pl.read_parquet(
        OLD / "validation_predictions.parquet", columns=key + ["baseline"]
    )
    joined = saved.join(scores, on=key, how="left", validate="1:1")
    assert joined.height == 662210 and joined["score"].null_count() == 0
    err = np.abs(joined["baseline"].to_numpy() - joined["score"].to_numpy())
    ranking = (
        joined.with_columns(
            pl.col("baseline").rank("dense").over("feed_id").alias("a"),
            pl.col("score").rank("dense").over("feed_id").alias("b"),
        )
        .select((pl.col("a") != pl.col("b")).sum())
        .item()
    )
    info = dict(
        raw_rows=len(raw),
        compared=len(err),
        matching_scores=int((err == 0).sum()),
        max_abs=float(err.max()),
        rows_different_dense_rank=int(ranking),
    )
    (HERE / "cat-features.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
