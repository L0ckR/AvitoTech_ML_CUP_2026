"""Score unchanged heldout CatBoost and production LightGBM on official validation."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from catboost import CatBoostClassifier, Pool

from experiments.neural_fulltrain_20261117.compare import digest
from item_priors import add_item_priors

ROOT = Path(__file__).resolve().parents[3]
PREPARED = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features/val")
H1 = Path("/tmp/avito-fulltrain/hypothesis-results/hypotheses-r02/h1/run.json")
FIT_END = 1790110848


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = ROOT / "solution"
    cb_file, lgb_file = root/"catboost.cbm", root/"lightgbm.txt"
    expected = json.loads(H1.read_text())["tree_model_hashes"]
    for file in (cb_file,lgb_file):
        if digest(file) != expected[file.name]:
            raise ValueError("Trees differ from the exact archived H1 assets")
    if not json.loads((root/"report.json").read_text())["training"]["lightgbm_binned"]["shards"]:
        raise ValueError("Expected the production-only LightGBM")
    cb = CatBoostClassifier().load_model(str(cb_file))
    light = lgb.Booster(model_file=str(lgb_file))
    raw = pl.read_parquet(sorted(PREPARED.glob("*.parquet")))
    frame = add_item_priors(raw, pl.read_parquet(root/"item_priors.parquet"))
    eval_rows = frame.filter(pl.col("timestamp") > FIT_END)
    cb_scores = cb.predict(Pool(eval_rows.select(cb.feature_names_),cat_features=["category_id"],thread_count=4),
                           prediction_type="RawFormulaVal",thread_count=4)
    lgb_scores = light.predict(frame.select(pl.col(light.feature_name()).cast(pl.Float32)).to_numpy(),num_threads=4)
    if not np.isfinite(cb_scores).all() or not np.isfinite(lgb_scores).all():
        raise ValueError("Invalid frozen tree score")
    output = frame.select("feed_id","item_id","target").with_columns(pl.Series("lightgbm",lgb_scores.astype(np.float32)))
    output = output.join(
        eval_rows.select("feed_id","item_id").with_columns(pl.Series("catboost",cb_scores.astype(np.float32))),
        on=["feed_id","item_id"],how="left",validate="1:1",maintain_order="left",
    ).sort("feed_id","item_id")
    output.write_parquet(args.output,compression="zstd")


if __name__ == "__main__":
    main()
