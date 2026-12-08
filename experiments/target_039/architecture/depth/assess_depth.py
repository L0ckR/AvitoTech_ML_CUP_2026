"""Replay archived r02 ranks and evaluate the one fixed depth comparison."""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
if not (HERE / "assess.py").is_file():
    sys.path.insert(0, str(HERE.parents[2] / "leader_pilots_20261118"))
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

ARMS = ("depth2", "depth4")
TEST = "submission.parquet"
VALIDATION = "validation_predictions.parquet"


def assess(main, runs, output, template, metadata, sid_policy):
    expected, per = raw_validation(metadata)
    archived = [
        checked_validation(main / f"seed-{seed}" / VALIDATION, expected)
        for seed in SEEDS
    ]
    original = checked_validation(main / "ensemble-validation.parquet", expected)
    original_scores = check_original_ensemble(archived, original)
    per = per.with_columns(
        pl.Series("r02", metrics_for(per, expected, original_scores))
    )

    sid = (
        pl.read_parquet(sid_policy)
        .with_columns(pl.col("feed_id").cast(pl.Int64))
        .sort("feed_id")
    )
    if not sid["feed_id"].equals(per["feed_id"]):
        raise ValueError("Cached SID validation coverage differs from official feeds")
    np.testing.assert_allclose(sid["r02"], per["r02"], rtol=0, atol=1e-12)
    counts = expected.group_by("feed_id").len().sort("feed_id")
    active = counts["len"].is_between(51, 119)
    if active.sum() != 1_895:
        raise ValueError("The fixed SID policy should cover 1,895 evaluation feeds")
    reference = np.where(
        active.to_numpy(),
        sid["deployment_behavioral"].to_numpy(),
        per["r02"].to_numpy(),
    )
    per = per.with_columns(pl.Series("sid_51_119", reference))

    feed, item = (expected[name].to_numpy() for name in KEYS)
    files = {}
    for arm in ARMS:
        run = runs / arm
        manifest = json.loads((run / "run.json").read_text())
        if manifest["state"] != "completed" or manifest["config"]["seed"] != 666:
            raise ValueError("Incomplete paired randomized fit")
        files[arm] = {
            "selected_epoch": manifest["selected_epoch"],
            "hashes": {
                name: digest(run / name) for name in ("run.json", VALIDATION, TEST)
            },
        }
        scored = checked_validation(run / VALIDATION, expected)
        single = ordinal(feed, item, scored["score"].to_numpy())
        deployment = independent_ensemble([*archived, scored])
        per = per.with_columns(
            pl.Series(arm, metrics_for(per, expected, single)),
            pl.Series(f"ensemble_{arm}", metrics_for(per, expected, deployment)),
        )

    estimates = {}
    for split, is_tuning in (("tuning", True), ("late", False)):
        part = per.filter(pl.col("tuning") == is_tuning)
        estimates[split] = {
            name: record(part, base, test)
            for name, base, test in (
                ("single_depth4_vs_depth2", "depth2", "depth4"),
                ("ensemble_depth4_vs_depth2", "ensemble_depth2", "ensemble_depth4"),
                ("ensemble_depth4_vs_r02", "r02", "ensemble_depth4"),
                ("ensemble_depth4_vs_sid_51_119", "sid_51_119", "ensemble_depth4"),
            )
        }
    output.mkdir(parents=True, exist_ok=True)
    per.write_parquet(output / "per_feed.parquet", compression="zstd")
    test = (
        pl.read_parquet(template, columns=KEYS)
        .with_columns(pl.col(KEYS).cast(pl.Int64))
        .sort(KEYS)
    )
    if len(test) != 2_904_806 or test["feed_id"].n_unique() != 28_595:
        raise ValueError("Unexpected official test template coverage")
    archived_test = [
        checked_scores(main / f"seed-{seed}" / TEST, test) for seed in SEEDS
    ]
    check_original_ensemble(
        archived_test, checked_scores(main / "submission-ensemble.parquet", test)
    )
    test_files = {}
    for arm in ARMS:
        candidate = checked_scores(runs / arm / TEST, test)
        scores = independent_ensemble([*archived_test, candidate])
        filename = f"submission-depth-pilot-{arm}.parquet"
        write_submission(
            test.with_columns(pl.Series("score", scores)), template, output / filename
        )
        test_files[arm] = {"file": filename, "sha256": digest(output / filename)}
    result = {
        "state": "completed",
        "evaluation": estimates,
        "predictions": files,
        "test": test_files,
        "reference_sid_parquet_sha256": digest(sid_policy),
        "comparison": "25% new member plus 25% each archived r02 member",
    }
    write_json(output / "report.json", result)
    print(json.dumps(result), flush=True)
