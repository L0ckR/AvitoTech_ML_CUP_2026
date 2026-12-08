"""Compute both published metrics from independently key-joined archived logits and untouched reference replays."""

import argparse, json
from pathlib import Path
import sys
import numpy as np
import polars as pl
from .stage import WORK, HERE, GOLD, OLD, RAW_VAL, FOLD

sys.path.insert(0, str(GOLD))
from calculate_metrics import metrics

R02 = Path("solution/history-neural-fulltrain-r02/ensemble-validation.parquet")
ARCH_NN = Path(
    "/tmp/avito-ml-cup-2026/transformer/official-five-epochs/holdout_predictions.parquet"
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--replays", nargs="*", default=[])
    args = p.parse_args()
    key = ["feed_id", "item_id"]
    truth = (
        pl.scan_parquet(str(RAW_VAL / "impressions/*.parquet"))
        .select("feed_id", "item_id", "target", "timestamp")
        .filter(pl.col("timestamp") > FOLD)
        .explode("item_id", "target")
        .collect()
        .sort(key)
    )
    result = {}
    allfiles = {
        "r02": (R02, "score"),
        "older_transformer_randomized_only": (ARCH_NN, "score"),
        "older_catboost16": (OLD / "validation_predictions.parquet", "baseline"),
    }
    for k in args.replays:
        allfiles[k] = (WORK / (k + "-validation.parquet"), "score")
    for arm, (path, column) in allfiles.items():
        score = (
            pl.read_parquet(path, columns=key + [column])
            .rename({column: "score"})
            .sort(key)
        )
        d = truth.join(score, on=key, how="left", validate="1:1")
        assert (
            len(d) == len(truth) == 662210
            and not d["score"].null_count()
            and d["score"].is_finite().all()
        )
        result[arm] = {
            nm: metrics(d.filter(m))
            for nm, m in [
                ("early", pl.col("timestamp") <= 1790233728),
                ("late", pl.col("timestamp") > 1790233728),
            ]
        }
        print(arm, {w: round(z["ndcg"], 8) for w, z in result[arm].items()}, flush=True)
    (
        HERE / ("replay-metrics.json" if args.replays else "archived-metrics.json")
    ).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
