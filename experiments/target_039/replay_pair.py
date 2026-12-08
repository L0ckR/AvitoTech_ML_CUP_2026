"""Verify a downloaded pair and measure its ensemble with the incumbent SID gate."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/leader_pilots_20261118"))
from assess import checked_validation, metrics_for, raw_validation, record
from compare import KEYS, SEEDS, checked_scores, digest, independent_ensemble
from evaluate import write_submission
from joint_analysis import holm

RAW = Path("/tmp/avito-ml-cup-2026/neural-raw")
MAIN = Path("/tmp/avito-fulltrain/results/train-r02")
SID = ROOT / "experiments/sid_next_item/segments"
GATE_VAL = SID / "history-val.parquet"
GATE_RECEIPT = SID / "public-result-51-119.json"
VALIDATION = "validation_predictions.parquet"
SUBMISSION = "submission.parquet"


def gate_mask(expected):
    count = expected.group_by("feed_id").len().sort("feed_id")
    return count.with_columns(pl.col("len").is_between(51, 119).alias("sid"))


def ensemble_files(download, arms):
    comparisons = download / "comparison"
    report = json.loads((comparisons / "report.json").read_text())
    arm_data = report.get("predictions", report.get("provenance", report.get("inputs")))
    for arm in arms:
        sources = arm_data[arm].get("hashes", arm_data[arm])
        for name in ("run.json", VALIDATION, SUBMISSION):
            if digest(download / "runs" / arm / name) != sources[name]:
                raise ValueError(f"Unexpected hash for {arm}/{name}")
        file = report["test"][arm]
        exported = comparisons / file["file"]
        if digest(exported) != file["sha256"]:
            raise ValueError(f"Unexpected hash for {exported}")
        yield arm, exported


def replay(args):
    arms = dict(ensemble_files(args.download, args.arms))
    expected, per = raw_validation(args.metadata)
    masks = gate_mask(expected)
    if not masks["feed_id"].equals(per["feed_id"]):
        raise ValueError("Validation gate is misaligned")
    active = masks["sid"].to_numpy()
    sid = pl.read_parquet(GATE_VAL).with_columns(pl.col("feed_id").cast(pl.Int64)).sort("feed_id")
    if not sid["feed_id"].equals(per["feed_id"]) or active.sum() != 1_895:
        raise ValueError("Validation does not reproduce the incumbent gate")
    val_seeds = [checked_validation(MAIN / f"seed-{seed}" / VALIDATION, expected) for seed in SEEDS]
    baseline = metrics_for(per, expected, independent_ensemble(val_seeds))
    np.testing.assert_allclose(sid["r02"], baseline, rtol=0, atol=1e-12)
    incumbent = np.where(active, sid["deployment_behavioral"].to_numpy(), baseline)
    per = per.with_columns(pl.Series("r02", baseline), pl.Series("incumbent", incumbent))
    remote_per = pl.read_parquet(args.download / "comparison/per_feed.parquet").sort("feed_id")
    if not per.select("feed_id", "tuning").equals(remote_per.select("feed_id", "tuning")):
        raise ValueError("Kaggle comparison has different validation metadata")
    for arm in arms:
        candidate = checked_validation(args.download / "runs" / arm / VALIDATION, expected)
        scores = independent_ensemble([*val_seeds, candidate])
        ndcg = metrics_for(per, expected, scores)
        np.testing.assert_allclose(ndcg, remote_per[f"ensemble_{arm}"], atol=1e-12, rtol=0)
        per = per.with_columns(
            pl.Series(arm, ndcg), pl.Series(f"{arm}_preserve_sid", np.where(active, incumbent, ndcg)),
        )

    test = pl.read_parquet(args.template, columns=KEYS).with_columns(pl.col(KEYS).cast(pl.Int64)).sort(KEYS)
    if len(test) != 2_904_806 or test["feed_id"].n_unique() != 28_595:
        raise ValueError("Unexpected official test coverage")
    policy = json.loads(GATE_RECEIPT.read_text())
    incumbent_file = ROOT / policy["local_artifact"]
    if digest(incumbent_file) != policy["local_sha256"]:
        raise ValueError("The local incumbent file changed")
    fixed = checked_scores(incumbent_file, test)
    test_masks = gate_mask(test)
    if test_masks["sid"].sum() != 7_704:
        raise ValueError("The official test gate should cover 7,704 feeds")
    eligible = np.repeat(test_masks["sid"].to_numpy(), test_masks["len"].to_numpy())
    test_seeds = [checked_scores(MAIN / f"seed-{seed}" / SUBMISSION, test) for seed in SEEDS]
    artifacts = {}
    for arm, exported in arms.items():
        predictions = checked_scores(args.download / "runs" / arm / SUBMISSION, test)
        full = checked_scores(exported, test)
        np.testing.assert_array_equal(full["score"], independent_ensemble([*test_seeds, predictions]))
        scores = np.where(eligible, fixed["score"].to_numpy(), full["score"].to_numpy())
        artifacts[arm] = {"all_feeds": {"file": str(exported), "sha256": digest(exported)}}
        artifacts[arm]["preserve_sid"] = {
            "replaced_feeds": int(test_masks["sid"].sum()),
            "changed_candidate_ranks_vs_incumbent": int((scores != fixed["score"].to_numpy()).sum()),
        }
        if args.export == arm:
            path = args.output / f"submission-{args.name}-{arm}-preserve-sid.parquet"
            write_submission(test.with_columns(pl.Series("score", scores)), args.template, path)
            np.testing.assert_array_equal(checked_scores(path, test)["score"], scores)
            artifacts[arm]["preserve_sid"].update(file=str(path), sha256=digest(path))

    splits = {name: per.filter(pl.col("tuning") == tuning) for name, tuning in (("tuning", True), ("late", False))}
    names = (*arms, *(f"{arm}_preserve_sid" for arm in arms))
    effects = {name: {split: record(part, "incumbent", name) for split, part in splits.items()} for name in names}
    adjusted = holm([max(row["p_signflip_two_sided"] for row in effects[name].values()) for name in names])
    value = {
        "source_report_sha256": digest(args.download / "comparison/report.json"),
        "incumbent_test_sha256": policy["local_sha256"],
        "test_rows": len(test),
        "test_feeds": len(test_masks),
        "test": artifacts,
        "vs_incumbent": effects,
        "holm_over_max_tuning_late_p": dict(zip(names, adjusted.tolist())),
        "comparison": "Full pilot ensemble or original SID gate kept intact with pilot ensemble elsewhere.",
        "limitation": "Both time slices have informed model development; the additional gate-preserving comparison is exploratory.",
    }
    per.write_parquet(args.output / "per-feed.parquet", compression="zstd")
    (args.output / "verification.json").write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    print(json.dumps(effects, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name")
    cli.add_argument("download", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--arms", nargs=2, required=True)
    cli.add_argument("--export", help="Write the gate-preserving test artifact for this arm")
    cli.add_argument("--metadata", type=Path, required=True)
    cli.add_argument("--template", type=Path, default=RAW / "test/sample_submission.parquet")
    options = cli.parse_args()
    if len(set(options.arms)) != 2 or (options.export is not None and options.export not in options.arms):
        cli.error("Supply two distinct arms and select one of them for export")
    options.output.mkdir(parents=True, exist_ok=True)
    replay(options)
