"""Validate and compare the fixed final sequential and interleaved checkpoints."""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
if not (HERE / "assess.py").is_file():
    sys.path.insert(0, str(HERE.parents[1] / "leader_pilots_20261118"))
from assess import (
    check_original_ensemble,
    checked_validation,
    metrics_for,
    raw_validation,
    record,
)
from compare import KEYS, SEEDS, checked_scores, digest, independent_ensemble, ordinal
from evaluate import write_submission
from neural_prepare import write_json

ARMS = ("sequential", "interleaved")
VALIDATION = "validation_predictions.parquet"
TEST = "submission.parquet"


def assess(main, runs, output, template, metadata, sid_policy):
    expected, per = raw_validation(metadata)
    seeds_val = [
        checked_validation(main / f"seed-{seed}" / VALIDATION, expected)
        for seed in SEEDS
    ]
    original = checked_validation(main / "ensemble-validation.parquet", expected)
    r02_scores = check_original_ensemble(seeds_val, original)
    per = per.with_columns(pl.Series("r02", metrics_for(per, expected, r02_scores)))

    sid = (
        pl.read_parquet(sid_policy)
        .with_columns(pl.col("feed_id").cast(pl.Int64))
        .sort("feed_id")
    )
    if not sid["feed_id"].equals(per["feed_id"]):
        raise ValueError("Cached SID policy coverage does not match official feeds")
    np.testing.assert_allclose(sid["r02"], per["r02"], rtol=0, atol=1e-12)
    length = expected.group_by("feed_id").len().sort("feed_id")["len"]
    active = length.is_between(51, 119).to_numpy()
    fixed_policy = np.where(
        active, sid["deployment_behavioral"].to_numpy(), per["r02"].to_numpy()
    )
    per = per.with_columns(pl.Series("sid_51_119", fixed_policy))
    feed, item = (expected[name].to_numpy() for name in KEYS)
    provenance = {}
    for arm in ARMS:
        path = runs / arm
        status = json.loads((path / "run.json").read_text())
        if status["state"] != "completed" or status["arm"] != arm:
            raise ValueError(f"Missing final {arm} checkpoint")
        provenance[arm] = {
            key: digest(path / key)
            for key in ("run.json", "model.pt", VALIDATION, TEST)
        }
        candidate = checked_validation(path / VALIDATION, expected)
        individual = ordinal(feed, item, candidate["score"].to_numpy())
        pooled = independent_ensemble([*seeds_val, candidate])
        per = per.with_columns(
            pl.Series(arm, metrics_for(per, expected, individual)),
            pl.Series(f"ensemble_{arm}", metrics_for(per, expected, pooled)),
        )
    contrasts = (
        ("single_interleaved_vs_sequential", "sequential", "interleaved"),
        (
            "ensemble_interleaved_vs_sequential",
            "ensemble_sequential",
            "ensemble_interleaved",
        ),
        ("ensemble_interleaved_vs_r02", "r02", "ensemble_interleaved"),
        ("ensemble_interleaved_vs_sid_51_119", "sid_51_119", "ensemble_interleaved"),
    )
    metrics = {}
    for split, tuning in (("tuning", True), ("late", False)):
        part = per.filter(pl.col("tuning") == tuning)
        metrics[split] = {
            name: record(part, reference, candidate)
            for name, reference, candidate in contrasts
        }
    output.mkdir(parents=True, exist_ok=True)
    per.write_parquet(output / "per_feed.parquet", compression="zstd")
    test = (
        pl.read_parquet(template, columns=KEYS)
        .with_columns(pl.col(KEYS).cast(pl.Int64))
        .sort(KEYS)
    )
    if len(test) != 2_904_806 or test["feed_id"].n_unique() != 28_595:
        raise ValueError("Unexpected official template coverage")
    archived = [checked_scores(main / f"seed-{seed}" / TEST, test) for seed in SEEDS]
    check_original_ensemble(
        archived, checked_scores(main / "submission-ensemble.parquet", test)
    )
    submissions = {}
    for arm in ARMS:
        prepared = checked_scores(runs / arm / TEST, test)
        scores = independent_ensemble([*archived, prepared])
        filename = f"submission-joint-pilot-{arm}.parquet"
        write_submission(
            test.with_columns(pl.Series("score", scores)), template, output / filename
        )
        submissions[arm] = {"file": filename, "sha256": digest(output / filename)}
    result = {
        "state": "completed",
        "metrics": metrics,
        "provenance": provenance,
        "test": submissions,
        "reference_sid_sha256": digest(sid_policy),
        "comparison": "Fixed final checkpoints. Each new member receives 25%; each archived r02 member receives 25%.",
    }
    write_json(output / "report.json", result)
    print(json.dumps(result), flush=True)
