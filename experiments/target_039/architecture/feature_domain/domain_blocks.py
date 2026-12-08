"""Measure the holdout domain-classifier contribution of f1–f5."""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from domain_overlap import (
    FIT_END,
    PRODUCTION,
    TUNE_END,
    VALIDATION,
    fit_origin,
    origin_probability,
    summarize,
)

ABSOLUTE = tuple(f"f{i}" for i in range(1, 6))


def auc(negative, positive):
    ranks = pl.Series(np.r_[negative, positive]).rank("average").to_numpy()
    n0, n1 = len(negative), len(positive)
    return float((ranks[n0:].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


def fit_and_check():
    label_free_protocol = json.loads(
        (HERE.parent / "frozen-density-fit.json").read_text()
    )
    production = {}
    for split in ("fit", "check"):
        names = label_free_protocol[f"production_{split}_shards"]
        production[split] = summarize([PRODUCTION / name for name in names])
    raw = summarize(sorted(VALIDATION.glob("*.parquet")))
    frames = [
        production["fit"],
        raw.filter(pl.col("timestamp") <= FIT_END),
        production["check"],
        raw.filter(pl.col("timestamp") > TUNE_END),
    ]
    raw_fields = [
        name for name in frames[0].columns if name not in ("feed_id", "timestamp")
    ]
    structured = [name for name in raw_fields if name.split("_")[0] not in ABSOLUTE]
    centered = [
        frame.with_columns(
            (pl.col(f"{field}_max") - pl.col(f"{field}_mean")).alias(
                f"{field}_centered_max"
            )
            for field in ABSOLUTE
        )
        for frame in frames
    ]
    dependencies = [
        ("all", raw_fields),
        ("structure_only", structured),
        (
            "structure_and_location_free_f",
            structured
            + [
                f"{name}_{suffix}"
                for name in ABSOLUTE
                for suffix in ("std", "centered_max")
            ],
        ),
        *(
            (
                f"leave_out_{field}",
                [c for c in raw_fields if not c.startswith(field + "_")],
            )
            for field in ABSOLUTE
        ),
        *(
            (
                f"structure_plus_{field}",
                [*structured, *[c for c in raw_fields if c.startswith(field + "_")]],
            )
            for field in ABSOLUTE
        ),
    ]
    metrics = {}
    train, fit, prod_hold, late = centered
    for estimator, fields in dependencies:
        model = fit_origin(train, fit, fields)
        production_scores = origin_probability(model, prod_hold)
        validation_scores = origin_probability(model, late)
        metrics[estimator] = auc(production_scores, validation_scores)
    if not np.isclose(
        metrics["all"],
        label_free_protocol["domain_auc_on_disjoint_production_and_randomized"],
        atol=1e-10,
        rtol=0,
    ):
        raise ValueError("Full domain model differs from the frozen diagnostic")
    return {
        "source_feeds": {
            name: len(frame)
            for name, frame in zip(
                (
                    "production_fit",
                    "randomized_fit",
                    "production_held",
                    "randomized_late",
                ),
                frames,
            )
        },
        "heldout_auc": metrics,
        "unique_auc_contribution": {
            field: metrics["all"] - metrics[f"leave_out_{field}"] for field in ABSOLUTE
        },
        "standalone_auc_contribution": {
            field: metrics[f"structure_plus_{field}"] - metrics["structure_only"]
            for field in ABSOLUTE
        },
    }


if __name__ == "__main__":
    result = fit_and_check()
    (HERE / "block-results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(result), flush=True)
