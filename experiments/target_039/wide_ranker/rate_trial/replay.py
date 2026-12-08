"""Independently score the paired learning-rate trial on complete official held feeds."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from experiments.neural_fulltrain_20261117.compare import (
    KEYS, digest, independent_ensemble, ordinal, paired_bootstrap,
)
from experiments.target_039.production_coverage.full_compare import load_prediction, load_reference
from experiments.target_039.wide_ranker.replay import (
    R02, SEEDS, SID_CACHE, SID_PREDICTIONS, VAL, equal_fields, randomized_schedule,
    rank_metrics, read_json, sid_ranks,
)
from experiments.target_039.wide_ranker.score_drift import compare_changes

FACTORS = {"equal": 1.0, "scaled_80": 0.8, "scaled_55": 0.55}
ARCHIVED = ("v1_narrow", "v1_wide")
BATCH_SIZE = 64
EPOCHS = 2
UPDATES_PER_EPOCH = 118
V1 = Path("/tmp/avito-width-paired-v1")


def v1_sources(root, execution):
    references = {
        name: (arm, "R") for name, arm in zip(ARCHIVED, ("narrow", "wide"), strict=True)
    }
    references["start"] = ("wide", "P")
    paths = {}
    for seed in SEEDS:
        prefix = root / f"seed-{seed}"
        receipt = execution["seeds"][str(seed)]
        for name, (arm, phase) in references.items():
            relative = f"{arm}/validation-{phase}.parquet"
            path = prefix / relative
            if digest(path) != receipt["files"][relative]:
                raise ValueError(f"Archived v1 prediction differs from its receipt at {path}")
            paths[seed, name] = path
    return paths


def audit_training(runs, v1, archived, raw):
    execution_path = runs / "rate-execution.json"
    execution = read_json(execution_path)
    equal_fields(execution, {"state": "completed"}, str(execution_path))
    if "source_execution_sha256" in execution:
        equal_fields(execution, {"source_execution_sha256": digest(v1 / "width-execution.json")}, str(execution_path))
    if "multipliers" in execution:
        equal_fields(execution, {"multipliers": FACTORS}, str(execution_path))
    if "accelerator" in execution:
        equal_fields(execution, {"accelerator": archived["accelerator"]}, str(execution_path))
    paths, audits = {}, {}
    predicted = {f"{arm}/validation-R.parquet" for arm in FACTORS}
    for seed in SEEDS:
        prefix = runs / f"seed-{seed}"
        source = v1 / f"seed-{seed}/wide/model-P.pt"
        parent = archived["seeds"][str(seed)]
        pinned = parent["files"]["wide/model-P.pt"]
        if source.is_file() and digest(source) != pinned:
            raise ValueError(f"Starting model differs from the archived checkpoint at {source}")
        schedule = randomized_schedule(raw, seed, BATCH_SIZE, EPOCHS)
        if schedule["fit_feeds"] != 7_533 or schedule["feed_visits"] != 15_066:
            raise ValueError("Unexpected randomized fit roster")
        equal_fields(parent["randomized"], schedule, f"v1 training visits for seed {seed}")
        path = prefix / "receipt.json"
        trace = read_json(path)
        equal_fields(trace, {
            **schedule, "updates": EPOCHS * UPDATES_PER_EPOCH, "checkpoint_sha256": pinned,
            "seed": seed, "training_dtype": parent["inputs"]["training_dtype"],
        }, str(path))
        if "seeds" in execution and trace != execution["seeds"][str(seed)]:
            raise ValueError(f"Global and per-seed receipts differ for seed {seed}")
        if (
            not isinstance(trace["overflow_retries"], int)
            or trace["overflow_retries"] < 0
            or len(trace["epochs"]) != EPOCHS
        ):
            raise ValueError(f"Invalid training budget or overflow report in {path}")
        for i, (fresh, original) in enumerate(zip(trace["epochs"], parent["randomized"]["epochs"], strict=True), 1):
            equal_fields(fresh, {"epoch": i, "updates": UPDATES_PER_EPOCH}, f"{path}, epoch {i}")
            if set(fresh["lr"]) != set(FACTORS):
                raise ValueError(f"Expected learning rates for every paired arm at {path}")
            for arm, factor in FACTORS.items():
                np.testing.assert_allclose(fresh["lr"][arm], original["learning_rate"] * factor, rtol=0, atol=1e-16)
        files = trace["files"]
        model_files = set(files) - predicted
        model_paths = [Path(relative) for relative in model_files]
        if (
            not predicted <= set(files)
            or len(model_paths) != len(FACTORS)
            or any(len(relative.parts) != 2 or relative.suffix != ".pt" for relative in model_paths)
            or {relative.parts[0] for relative in model_paths} != set(FACTORS)
            or any(not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha)
                   for sha in files.values())
        ):
            raise ValueError(f"Expected sealed predictions and one checkpoint for each arm in {path}")
        models_verified = []
        for item, expected_sha in files.items():
            member = prefix / item
            if item in model_files and not member.is_file():
                continue
            if digest(member) != expected_sha:
                raise ValueError(f"Downloaded output differs from the seed receipt at {member}")
            if item in model_files:
                models_verified.append(item)
        for arm in FACTORS:
            paths[seed, arm] = prefix / arm / "validation-R.parquet"
        audits[str(seed)] = {
            "receipt_sha256": digest(path), "p_checkpoint_locally_verified": source.is_file(),
            "model_files_locally_verified": sorted(models_verified), **trace,
        }
    return paths, {"execution_sha256": digest(execution_path), "seeds": audits}


def reproduction(fresh, archived, feed, item, label, lengths, waves):
    rank_fresh, rank_old = (ordinal(feed, item, score) for score in (fresh, archived))
    ndcg_fresh, _ = rank_metrics(feed, label, rank_fresh, lengths)
    ndcg_old, _ = rank_metrics(feed, label, rank_old, lengths)
    starts = np.r_[0, np.cumsum(lengths[:-1])]
    rank_change = rank_fresh != rank_old
    ranks_per_feed = np.add.reduceat(rank_change, starts)
    highest = np.repeat(lengths, lengths)
    top_change = (rank_fresh == highest) != (rank_old == highest)
    top_per_feed = np.logical_or.reduceat(top_change, starts)
    distance = np.abs(fresh.astype(np.float64) - archived.astype(np.float64))
    diff_by_feed = ndcg_fresh - ndcg_old
    scores = {}
    for wave, take in waves.items():
        rows = np.repeat(take, lengths)
        scores[wave] = {
            "max_abs_logit_difference": float(distance[rows].max()),
            "mean_abs_logit_difference": float(distance[rows].mean()),
            "scores_bitwise_equal": bool(np.array_equal(fresh[rows].view(np.uint32), archived[rows].view(np.uint32))),
            "different_candidate_ranks": int(ranks_per_feed[take].sum()),
            "feeds_with_rank_change": int((ranks_per_feed[take] > 0).sum()),
            "different_top_candidate_feeds": int(top_per_feed[take].sum()),
            "feeds_with_ndcg_change": int((diff_by_feed[take] != 0).sum()),
            "max_abs_per_feed_ndcg_difference": float(np.abs(diff_by_feed[take]).max()),
            "mean_delta_ndcg": float(diff_by_feed[take].mean()),
        }
    return scores


def score(paths, raw, r02, sid, sid_cache, training):
    expected, meta, baseline_rank, baseline_ndcg, incumbent, hashes = load_reference(raw, r02, sid_cache)
    feed, item, label = (expected[k].to_numpy() for k in (*KEYS, "target"))
    lengths = meta["n_candidates"].to_numpy().astype(np.int64)
    starts = np.r_[0, np.cumsum(lengths[:-1])]
    gate = meta["sid_active"].to_numpy()
    by_row = np.repeat(gate, lengths)
    effective_sid = np.where(by_row, sid_ranks(r02, sid, expected, baseline_rank, hashes), baseline_rank)
    metrics = {
        "r02": rank_metrics(feed, label, baseline_rank, lengths),
        "sid": rank_metrics(feed, label, effective_sid, lengths),
    }
    np.testing.assert_allclose(metrics["r02"][0], baseline_ndcg, rtol=0, atol=1e-12)
    np.testing.assert_allclose(metrics["sid"][0], incumbent, rtol=0, atol=1e-12)
    early = meta["tuning"].to_numpy()
    waves = {"early": early, "late": ~early}
    forecasts = {key: load_prediction(path, expected) for key, path in paths.items()}
    hashes.update({f"{name}_{seed}": digest(path) for (seed, name), path in paths.items()})
    contrasts = []
    same_rate_reproduction, endpoint_drift = {}, {}
    for seed in SEEDS:
        raw_scores = {name: forecasts[seed, name]["score"].to_numpy() for name in (*FACTORS, *ARCHIVED, "start")}
        same_rate_reproduction[str(seed)] = reproduction(
            raw_scores["equal"], raw_scores["v1_wide"], feed, item, label, lengths, waves,
        )
        before = raw_scores["start"].astype(np.float64)
        endpoint_drift[str(seed)] = {
            f"{arm}_vs_equal": compare_changes(raw_scores["equal"] - before, raw_scores[arm] - before,
                                              starts, lengths, waves)
            for arm in ("scaled_80", "scaled_55", "v1_wide")
        }
        for name, raw_values in raw_scores.items():
            if name == "start":
                continue
            metrics[f"{name}_{seed}"] = rank_metrics(feed, label, ordinal(feed, item, raw_values), lengths)
        for arm, control in (("scaled_80", "equal"), ("scaled_55", "equal"), ("equal", "v1_wide")):
            contrasts.append((f"{arm}_{seed}", f"{control}_{seed}"))

    for name in (*FACTORS, *ARCHIVED):
        ensemble = independent_ensemble([forecasts[seed, name] for seed in SEEDS])
        metrics[name] = rank_metrics(feed, label, ensemble, lengths)
        blended = ordinal(feed, item, 3 * baseline_rank + ensemble)
        gated = np.where(by_row, effective_sid, blended)
        metrics[f"preserve_sid_{name}"] = rank_metrics(feed, label, gated, lengths)
    for arm, control in (
        ("scaled_80", "equal"), ("scaled_55", "equal"), ("scaled_55", "scaled_80"),
        ("equal", "v1_wide"), ("equal", "v1_narrow"),
        ("scaled_80", "v1_narrow"), ("scaled_55", "v1_narrow"),
    ):
        contrasts.extend(((arm, control), (f"preserve_sid_{arm}", f"preserve_sid_{control}")))
    contrasts.extend((f"preserve_sid_{arm}", "sid") for arm in FACTORS)

    clusters = meta["user_cluster"].to_numpy()
    validation = {}
    for wave, take in waves.items():
        pairs = {}
        for a, b in contrasts:
            ndcg_a, top_a = metrics[a]
            ndcg_b, top_b = metrics[b]
            ndcg = paired_bootstrap((ndcg_a - ndcg_b)[take], clusters[take])
            top1 = paired_bootstrap((top_a - top_b)[take], clusters[take])
            top1["delta_accuracy"] = top1.pop("delta_ndcg")
            pairs[f"{a}_vs_{b}"] = {"ndcg": ndcg, "top1": top1}
        validation[wave] = {
            "feeds": int(take.sum()), "sid_active_feeds": int((take & gate).sum()),
            "ndcg": {name: float(values[0][take].mean()) for name, values in metrics.items()},
            "top1": {name: float(values[1][take].mean()) for name, values in metrics.items()},
            "contrasts": pairs,
        }

    per_feed = meta.with_columns(
        [pl.Series(f"{name}_ndcg", values[0]) for name, values in metrics.items()]
        + [pl.Series(f"{name}_top1", values[1].astype(bool)) for name, values in metrics.items()]
    )
    report = {
        "state": "scored_rate_trial" if training is not None else "scored_v1_duplicate_fixture",
        "primary": "late scaled_80_vs_equal direct", "seeds": list(SEEDS), "lr_factors": FACTORS,
        "held_feeds": len(meta), "held_candidates": len(expected), "sid_gate": [51, 119],
        "entrant_rank_weight": .25, "training": training, "source_sha256": hashes,
        "same_rate_reproduction": same_rate_reproduction, "endpoint_drift_from_p": endpoint_drift,
        "validation": validation,
    }
    return report, per_feed


def run(args):
    v1_receipt = args.v1 / "width-execution.json"
    archive = read_json(v1_receipt)
    equal_fields(archive, {"state": "completed"}, str(v1_receipt))
    paths = v1_sources(args.v1, archive)
    training = None
    if args.fixture:
        paths.update({(seed, arm): paths[seed, "v1_wide"] for seed in SEEDS for arm in FACTORS})
    else:
        outputs, training = audit_training(args.runs, args.v1, archive, args.raw_val)
        paths.update(outputs)
    report, per_feed = score(paths, args.raw_val, args.r02, args.sid, args.sid_cache, training)
    report["v1_execution_sha256"] = digest(v1_receipt)
    if args.fixture:
        archived_metrics = args.v1 / "per-feed.parquet"
        if archived_metrics.is_file():
            previous = pl.read_parquet(archived_metrics).sort("feed_id")
            if not per_feed["feed_id"].equals(previous["feed_id"]):
                raise ValueError("Archived per-feed rows differ")
            for name in ARCHIVED:
                arm = name.removeprefix("v1_")
                for prefix in ("", "preserve_sid_"):
                    for measure in ("ndcg", "top1"):
                        fresh = per_feed[f"{prefix}{name}_{measure}"]
                        old = previous[f"{prefix}{arm}_R_{measure}"]
                        np.testing.assert_array_equal(fresh.to_numpy(), old.to_numpy())
        for wave in report["validation"].values():
            for a in FACTORS:
                if wave["ndcg"][a] != wave["ndcg"]["v1_wide"] or wave["top1"][a] != wave["top1"]["v1_wide"]:
                    raise ValueError("Fixture duplicates did not reproduce the archived width-v1 metrics")
            for name in ("scaled_80_vs_equal", "scaled_55_vs_equal", "equal_vs_v1_wide"):
                if wave["contrasts"][name]["ndcg"]["delta_ndcg"] != 0:
                    raise ValueError("Different ranking metrics for identical fixture predictions")
    if args.per_feed:
        per_feed.write_parquet(args.per_feed)
        report["per_feed_sha256"] = digest(args.per_feed)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({
        wave: values["contrasts"]["scaled_80_vs_equal"]
        for wave, values in report["validation"].items()
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--runs", type=Path, help="Downloaded rate trial outputs")
    source.add_argument("--fixture", action="store_true", help="Duplicate v1 to verify exact zero contrasts")
    parser.add_argument("--v1", type=Path, default=V1)
    parser.add_argument("--raw-val", type=Path, default=VAL)
    parser.add_argument("--r02", type=Path, default=R02)
    parser.add_argument("--sid", type=Path, default=SID_PREDICTIONS)
    parser.add_argument("--sid-cache", type=Path, default=SID_CACHE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-feed", type=Path)
    run(parser.parse_args())
