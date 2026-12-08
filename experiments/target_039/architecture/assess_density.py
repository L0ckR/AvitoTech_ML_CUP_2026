"""Check the paired density pilot against its control and released r02."""

import argparse
import json
import sys
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
if not (HERE / "assess.py").is_file():
    sys.path.insert(0, str(HERE.parents[1] / "leader_pilots_20261118"))
from assess import (
    checked_validation,
    check_original_ensemble,
    metrics_for,
    raw_validation,
    record,
)
from compare import KEYS, SEEDS, checked_scores, digest, independent_ensemble, ordinal
from evaluate import write_submission
from neural_prepare import write_json

ARMS = ("control", "density")
TEST = "submission.parquet"
VALIDATION = "validation_predictions.parquet"


def assess(main, runs, output, template, metadata):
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
    for split, tuning in (("tuning", True), ("late", False)):
        part = per.filter(pl.col("tuning") == tuning)
        estimates[split] = {
            name: record(part, base, study)
            for name, base, study in (
                ("single_density_vs_control", "control", "density"),
                ("ensemble_density_vs_control", "ensemble_control", "ensemble_density"),
                ("ensemble_density_vs_r02", "r02", "ensemble_density"),
                ("ensemble_control_vs_r02", "r02", "ensemble_control"),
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
        raise ValueError("Unexpected test template coverage")
    archived_test = [
        checked_scores(main / f"seed-{seed}" / TEST, test) for seed in SEEDS
    ]
    check_original_ensemble(
        archived_test, checked_scores(main / "submission-ensemble.parquet", test)
    )
    test_files = {}
    for arm in ARMS:
        predictions = checked_scores(runs / arm / TEST, test)
        scores = independent_ensemble([*archived_test, predictions])
        name = f"submission-density-pilot-{arm}.parquet"
        write_submission(
            test.with_columns(pl.Series("score", scores)), template, output / name
        )
        test_files[arm] = {"file": name, "sha256": digest(output / name)}
    result = {
        "state": "completed",
        "evaluation": estimates,
        "predictions": files,
        "test": test_files,
        "comparison": "25% new member plus 25% each archived r02 member",
        "suggested_pilot_gain": all(
            estimates[split][contrast]["ci95"][0] > 0
            for split in estimates
            for contrast in ("ensemble_density_vs_control", "ensemble_density_vs_r02")
        ),
    }
    write_json(output / "report.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("main", "runs", "output", "template", "metadata"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    assess(**vars(parser.parse_args()))
