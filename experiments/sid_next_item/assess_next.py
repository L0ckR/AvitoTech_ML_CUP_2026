"""Compare next-item SID pretraining, shuffled targets and ranking-only controls."""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
if (HERE / "pilot_assess.py").is_file():
    import pilot_assess as pilot
else:
    sys.path.insert(0, str(HERE.parents[1]))
    from experiments.leader_pilots_20261118 import assess as pilot

from compare import KEYS, SEEDS, checked_scores, digest, ordinal
from evaluate import ranking_metrics, write_submission

OPTIMIZATION_SEEDS = (666, 42)
ARMS = ("behavioral", "shuffled", "rank_only")
CANDIDATE = "submission-sid-next-r02.parquet"
R02_TEST_SHA = "d3839fb9d655535c729795747b31629105a008d184b42ee70ab695d791a191d5"
PRIMARY = {
    "behavioral_ensemble_vs_r02": ("deployment_behavioral", "r02"),
    "behavioral_ensemble_vs_shuffled_ensemble": ("deployment_behavioral", "deployment_shuffled"),
}
SECONDARY = {
    "behavioral_ensemble_vs_rank_only_ensemble": ("deployment_behavioral", "deployment_rank_only"),
    "shuffled_ensemble_vs_r02": ("deployment_shuffled", "r02"),
    "rank_only_ensemble_vs_r02": ("deployment_rank_only", "r02"),
    "behavioral_vs_shuffled": ("behavioral", "shuffled"),
    "behavioral_vs_rank_only": ("behavioral", "rank_only"),
}


def prediction_ranks(path, keys, validation):
    if validation:
        frame = pilot.checked_validation(path, keys)
    else:
        frame = checked_scores(path, keys)
    scores = frame["score"].to_numpy()
    if not np.isfinite(scores).all():
        raise ValueError(f"Scores must be finite at submission precision in {path}")
    return ordinal(frame["feed_id"].to_numpy(), frame["item_id"].to_numpy(), scores)


def model_records(runs, archived):
    specs = [(arm, seed, runs / arm / f"seed-{seed}") for arm in ARMS for seed in OPTIMIZATION_SEEDS]
    if archived:
        specs.append(("archived_sid", 666, archived))
    records = {}
    for arm, seed, folder in specs:
        run = json.loads((folder / "run.json").read_text())
        expected_arm = "semantic" if arm == "archived_sid" else arm
        if (run.get("state") != "completed" or run["config"]["seed"] != seed
                or run["config"]["arm"] != expected_arm):
            raise ValueError(f"Run identity/completion mismatch at {folder}")
        records[f"{arm}_{seed}"] = {
            "arm": arm, "seed": seed, "selected_epoch": run["selected_epoch"],
            "sha256": {name: digest(folder / name) for name in ("run.json", pilot.VALIDATION, pilot.TEST)},
        }
    return specs, records


def rank_variants(main, specs, keys, validation):
    source_name = pilot.VALIDATION if validation else pilot.TEST
    reference_name = "ensemble-validation.parquet" if validation else "submission-ensemble.parquet"
    feed, item = (keys[key].to_numpy() for key in KEYS)
    old_sum = np.zeros(len(keys), dtype=np.float64)
    for seed in SEEDS:
        old_sum += prediction_ranks(main / f"seed-{seed}" / source_name, keys, validation)
    baseline = ordinal(feed, item, old_sum)
    reference_path = main / reference_name
    reference = (pilot.checked_validation(reference_path, keys) if validation
                 else checked_scores(reference_path, keys))
    if not np.array_equal(baseline, reference["score"].to_numpy()):
        raise ValueError(f"Three incumbent seeds did not reproduce {reference_name}")
    output = {"r02": baseline}
    arm_sums = {arm: np.zeros(len(keys), dtype=np.float64) for arm in ARMS}
    for arm, seed, folder in specs:
        ranks = prediction_ranks(folder / source_name, keys, validation)
        if arm in arm_sums:
            arm_sums[arm] += ranks
        if validation:
            output[f"{arm}_{seed}"] = ranks
            output[f"deployment_{arm}_{seed}"] = ordinal(feed, item, old_sum + ranks)
    for arm in ARMS:
        if validation:
            output[arm] = ordinal(feed, item, arm_sums[arm])
        if validation or arm == "behavioral":
            # Keep r02's three member ranks unrounded. Weights are (2,2,2,1,1) / 8.
            output[f"deployment_{arm}"] = ordinal(feed, item, 2 * old_sum + arm_sums[arm])
    return output


def validation_scores(args, specs):
    expected, per = pilot.raw_validation(args.metadata)
    ranks = rank_variants(args.main, specs, expected, True)
    results = {}
    for name, values in ranks.items():
        per = per.with_columns(pl.Series(name, pilot.metrics_for(per, expected, values)))
    for split, flag, _ in pilot.SPLITS:
        subset = per.filter(pl.col("tuning") == flag)
        results[split] = {name: float(subset[name].mean()) for name in ranks}
        mask = expected["tuning"].to_numpy() == flag
        for name in ("r02", *(f"deployment_{arm}" for arm in ARMS)):
            official = ranking_metrics(expected["feed_id"].to_numpy()[mask],
                                       expected["target"].to_numpy()[mask], ranks[name][mask])
            np.testing.assert_allclose(official["ndcg"], results[split][name], atol=1e-12, rtol=0)
    return per, results


def compare(per, archived):
    contrasts = {**PRIMARY, **SECONDARY}
    if archived:
        contrasts["behavioral_seed666_vs_archived_sid666"] = ("behavioral_666", "archived_sid_666")
    results = {name: {} for name in contrasts}
    by_seed = {}
    for split, flag, _ in pilot.SPLITS:
        subset = per.filter(pl.col("tuning") == flag)
        for name, (left, right) in contrasts.items():
            results[name][split] = pilot.record(subset, right, left)
        by_seed[split] = {}
        for seed in OPTIMIZATION_SEEDS:
            desc = {}
            for prefix in ("", "deployment_"):
                true = subset[f"{prefix}behavioral_{seed}"].to_numpy()
                for control in ("shuffled", "rank_only"):
                    desc[f"{prefix}behavioral_minus_{control}"] = float(
                        (true - subset[f"{prefix}{control}_{seed}"].to_numpy()).mean()
                    )
            desc["deployment_behavioral_minus_r02"] = float(
                (subset[f"deployment_behavioral_{seed}"] - subset["r02"]).mean()
            )
            by_seed[split][str(seed)] = desc
    return results, by_seed


def export_test(args, specs, stage):
    template = pl.read_parquet(args.template, columns=KEYS)
    if (not all(template.schema[key].is_integer() for key in KEYS)
            or any(template.null_count().row(0)) or len(template) != 2904806
            or template["feed_id"].n_unique() != 28595
            or template.select(pl.struct(KEYS).n_unique()).item() != len(template)):
        raise ValueError("Official test template coverage changed")
    keys = template.with_columns(pl.col(KEYS).cast(pl.Int64)).sort(KEYS)
    ranks = rank_variants(args.main, specs, keys, False)
    expected = keys.with_columns(pl.Series("score", ranks["deployment_behavioral"]))
    write_submission(expected, args.template, stage / CANDIDATE)
    exported = checked_scores(stage / CANDIDATE, keys)
    if not exported.equals(expected) or pl.read_parquet_schema(stage / CANDIDATE) != {
        "feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32
    }:
        raise ValueError("Exported candidate schema or keyed predictions differ")
    return {"rows": len(keys), "feeds": keys["feed_id"].n_unique(),
            "template_sha256": digest(args.template), "candidate_sha256": digest(stage / CANDIDATE)}


def assess(args):
    if digest(args.main / "submission-ensemble.parquet") != R02_TEST_SHA:
        raise ValueError("Expected the r02 ensemble submitted for the reported Public result")
    specs, inputs = model_records(args.runs, args.rank_only)
    per, metrics = validation_scores(args, specs)
    comparisons, by_seed = compare(per, args.rank_only)
    gates = {name: all(row["delta_ndcg"] > 0 and row["ci95"][0] > 0
                       for row in comparisons[name].values()) for name in PRIMARY}
    recommended = all(gates.values())
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as tmp:
        stage = Path(tmp)
        test = export_test(args, specs, stage)
        per.write_parquet(stage / "per_feed.parquet", compression="zstd")
        report = {
            "state": "completed", "ndcg": metrics, "comparisons": comparisons,
            "by_optimization_seed": by_seed, "primary_passes_on_both_slices": gates,
            "recommended": "deployment_behavioral" if recommended else "r02",
            "candidate_file": CANDIDATE, "candidate_status": "recommended" if recommended else "experimental",
            "ensemble": {"r02_seed666": 0.25, "r02_seed42": 0.25, "r02_seed2026": 0.25,
                         "new_seed666": 0.125, "new_seed42": 0.125,
                         "ties": "Within-feed ordinal ranks, then ascending item_id for tied sums"},
            "statistics": "Marginal 95% paired user-cluster bootstrap (5000 draws) and two-sided sign-flip "
                          "(19999 draws); model seeds share one warm checkpoint. Both chronological slices "
                          "were used previously, and tuning is used for checkpoint selection.",
            "inputs": inputs, "test": test, "evaluator_sha256": digest(__file__),
            "r02_sha256": {key: digest(args.main / key) for key in
                           ("ensemble-validation.parquet", "submission-ensemble.parquet")},
        }
        (stage / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        for name in (CANDIDATE, "per_feed.parquet", "report.json"):
            os.replace(stage / name, args.output / name)
    print(json.dumps({"candidate_status": report["candidate_status"], "primary": gates,
                      "recommended": report["recommended"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("main", "runs", "metadata", "template", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--rank-only", type=Path, help="Archived single SID pilot without the next-item objective")
    assess(parser.parse_args())
