"""Independently audit and score the matched width pilot from saved validation forecasts."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from evaluate import ranking_metrics
from experiments.neural_fulltrain_20261117.compare import (
    KEYS, digest, independent_ensemble, ordinal, paired_bootstrap, per_feed_ndcg,
)
from experiments.target_039.production_coverage.full_compare import load_prediction, load_reference
from neural_train import FIT_END

SEEDS = (666, 42)
ARMS = ("narrow", "wide")
STAGES = ("init", "P", "R")
WIDTHS = {"narrow": 128, "wide": 256}
PARAMETERS = {"narrow": 723457, "wide": 2429953}
PRIOR_SHA = "8196fe48d75732ddf907925ce04c15af8fcd2716d2905d8923affb5e7816fee2"
R02 = Path("/tmp/avito-fulltrain/results/train-r02")
VAL = Path("/tmp/avito-model-plan/real_val")
SID_CACHE = ROOT / "solution/sid-next-item-20261118/per_feed.parquet"
SID_PREDICTIONS = Path("/tmp/avito-fulltrain/sid-next-results/sid-next/runs/behavioral")
COVERAGE = Path("/tmp/avito-production-coverage-kaggle-results-v1")
P0 = Path("/tmp/avito-coverage-p0-v1")


def read_json(path):
    return json.loads(path.read_text())


def equal_fields(record, expected, name):
    names = [key for key, value in expected.items() if record.get(key) != value]
    if names:
        raise ValueError(f"{name} disagrees on {names}")


def sources_for(runs):
    return {
        (seed, arm, stage): runs / f"seed-{seed}" / arm / f"validation-{stage}.parquet"
        for seed in SEEDS for arm in ARMS for stage in STAGES
    }


def audit_checkpoint(path, arm, stage, epoch, archive):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model_params = {**archive["model_params"], "width": WIDTHS[arm]}
    equal_fields(checkpoint, {
        "model_params": model_params, "feature_names": archive["feature_names"],
        "normalization": archive["normalization"], "training_phase": stage, "epoch": epoch,
    }, str(path))
    weights = checkpoint["state_dict"]
    if len(weights) != 46 or sum(w.numel() for w in weights.values()) != PARAMETERS[arm]:
        raise ValueError(f"Wrong expanded parameter count or shape in {path}")
    if not all(torch.isfinite(w).all().item() for w in weights.values()):
        raise ValueError(f"Non-finite model weights in {path}")


def schedule_hash(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def randomized_schedule(raw, seed, batch_size, epochs):
    meta = (
        pl.scan_parquet(sorted((raw / "impressions").glob("*.parquet")))
        .select("feed_id", "timestamp", "user_id", pl.col("item_id").list.len().alias("length"))
        .sort("timestamp", "feed_id").collect()
    )
    feed, times, users, widths = (meta[k].to_numpy() for k in meta.columns)
    held = times > FIT_END
    eligible = np.flatnonzero(~held & ((users <= 0) | ~np.isin(users, users[held])))
    rng = np.random.default_rng(seed)
    visits = []
    for _ in range(epochs):
        cohort = rng.permutation(eligible)
        cohort = cohort[np.argsort(widths[cohort] // 32, kind="stable")]
        batches = np.split(cohort, np.arange(batch_size, len(cohort), batch_size))
        visited = feed[np.concatenate([batches[index] for index in rng.permutation(len(batches))])]
        if len(np.unique(visited)) != len(eligible):
            raise ValueError("Independent randomized schedule must visit every eligible feed once per epoch")
        visits.append(visited)
    return {
        "fit_feeds": len(eligible), "feed_visits": sum(map(len, visits)),
        "schedule_sha256": schedule_hash(visits),
        "epoch_schedule_sha256": [schedule_hash(epoch) for epoch in visits],
    }


def audit_training(runs, raw, r02, coverage):
    global_receipt = read_json(runs / "width-execution.json")
    equal_fields(global_receipt, {
        "state": "completed", "phase": "done", "widths": WIDTHS, "parameters": PARAMETERS,
    }, "Kaggle execution")
    if set(global_receipt["seeds"]) != set(map(str, SEEDS)):
        raise ValueError("Incomplete seed data in Kaggle execution receipt")
    traces = {}
    protocol = read_json(HERE / "protocol.json")
    build = read_json(runs / "width-build.json")
    equal_fields(build, {"state": "verified_mounts", "seeds": list(SEEDS), "width_protocol": protocol}, "mounted build")
    source_hashes = build["sources_sha256"]
    for name in ("train_pair.py", "grow_checkpoint.py", "protocol.json"):
        path = HERE / name
        if source_hashes[str(path.relative_to(ROOT))] != digest(path):
            raise ValueError(f"Local {name} differs from mounted build")
    staging = read_json(coverage / "coverage-execution.json")["staging"]
    equal_fields(global_receipt["staging"], {
        key: staging[key] for key in ("raw_shards", "used_shards", "selected_feeds", "prior_map_sha256",
                                      "prior_table_sha256", "archive_source_crc32", "paired_plans")
    }, "production staging")
    p_feeds = protocol["production"]["unique_feeds"]
    p_steps = protocol["production"]["full_updates"]
    r_feeds = protocol["randomized"]["unique_eligible_feeds"]
    r_steps = protocol["randomized"]["full_updates"]
    r_passes = protocol["randomized"]["passes"]
    for seed in SEEDS:
        prefix = runs / f"seed-{seed}"
        short = read_json(prefix / "production.json")
        end = read_json(prefix / "completed.json")
        if end != global_receipt["seeds"][str(seed)]:
            raise ValueError(f"Global and per-seed completion disagree for {seed}")
        equal_fields(end, {
            "inputs": short["inputs"], "initial": short["initial"], "production": short["training"],
        }, f"two-stage receipt for {seed}")
        planned = read_json(coverage / f"seed-{seed}/production.json")["inputs"]["plan"]
        inputs = end["inputs"]
        archive_path = r02 / f"seed-{seed}/pretrained.pt"
        equal_fields(inputs, {
            "source_sha256": digest(archive_path),
            "position_archive_sha256": digest(r02 / f"seed-{seed}/pretrain-last.pt"),
            "runner_sha256": digest(HERE / "train_pair.py"),
            "growth_sha256": digest(HERE / "grow_checkpoint.py"),
            "prior_sha256": PRIOR_SHA,
            "plan": planned, "r_epochs": r_passes, "batch_size": protocol["batch_size"], "training_dtype": "torch.float16",
            "p_learning_rate": protocol["production"]["adamw_learning_rate"],
            "symmetry_break": protocol["wide_initialization"]["relative_antisymmetric_split"],
        }, f"fit anchors and schedule for {seed}")
        production = end["production"]
        equal_fields(production, {
            "updates": p_steps, "feed_visits": p_feeds, "unique_feeds": p_feeds,
            "schedule_sha256": planned["wide_schedule_sha256"],
            "optimizer_steps": {arm: p_steps for arm in ARMS}, "position_frozen": True,
            "candidate_visits": planned["candidate_exposures_per_arm"],
            "positive_visits": planned["positive_exposures_per_arm"],
        }, f"observed production schedule for {seed}")
        randomized = end["randomized"]
        schedule = randomized_schedule(raw, seed, protocol["batch_size"], r_passes)
        if schedule["fit_feeds"] != r_feeds:
            raise ValueError("Official randomized fit count differs from the pinned experiment")
        equal_fields(randomized, {"updates": r_steps, **schedule}, f"observed randomized schedule for {seed}")
        epochs = randomized["epochs"]
        if len(epochs) != r_passes or [row["updates"] for row in epochs] != [r_steps // r_passes] * r_passes:
            raise ValueError(f"Incomplete randomized epochs for {seed}")
        if set(end["files"]) != {
            f"{arm}/{name}" for arm in ARMS
            for name in ("validation-init.parquet", "validation-P.parquet", "validation-R.parquet", "model-P.pt", "model-R.pt")
        }:
            raise ValueError(f"Missing output artifacts for {seed}")
        if short["files"] != {name: sha for name, sha in end["files"].items() if "-R." not in name}:
            raise ValueError(f"First-stage artifact hashes changed for {seed}")
        for name, sha in end["files"].items():
            if digest(prefix / name) != sha:
                raise ValueError(f"Invalid checkpoint or score hash: seed {seed}/{name}")
        archive = torch.load(archive_path, map_location="cpu", weights_only=True)
        for arm in ARMS:
            for stage in ("P", "R"):
                epoch = 0 if stage == "P" else r_passes
                audit_checkpoint(prefix / arm / f"model-{stage}.pt", arm, stage, epoch, archive)
        traces[str(seed)] = {
            "completed_sha256": digest(prefix / "completed.json"), "source_sha256": inputs["source_sha256"],
            "initial": end["initial"], "production": production, "randomized": randomized,
        }
    plans = [trace["production"]["schedule_sha256"] for trace in traces.values()]
    r_plans = [trace["randomized"]["schedule_sha256"] for trace in traces.values()]
    if len(set(plans)) != len(SEEDS) or len(set(r_plans)) != len(SEEDS):
        raise ValueError("Both seeds report the same training order")
    return {
        "execution_sha256": digest(runs / "width-execution.json"),
        "build_sha256": digest(runs / "width-build.json"),
        "widths": WIDTHS, "parameters": PARAMETERS, "seeds": traces,
    }


def rank_metrics(feed, target, ranks, lengths):
    tops = np.flatnonzero(ranks == np.repeat(lengths, lengths))
    if len(tops) != len(lengths) or not np.array_equal(feed[tops], np.unique(feed)):
        raise ValueError("Expected exactly one first-ranked candidate per held feed")
    return per_feed_ndcg(feed, target, ranks)[1], target[tops].astype(np.float64)


def sid_ranks(r02, sid, expected, r02_rank, hashes):
    """Reconstruct candidate-level SID, needed for gated top-1 comparisons."""
    feed, item = (expected[k].to_numpy() for k in KEYS)

    def member(path):
        frame = load_prediction(path, expected)
        hashes[str(path)] = digest(path)
        return ordinal(feed, item, frame["score"].to_numpy())

    base_sum = sum(member(r02 / f"seed-{seed}/validation_predictions.parquet") for seed in (666, 42, 2026))
    np.testing.assert_array_equal(ordinal(feed, item, base_sum), r02_rank)
    sid_sum = sum(member(sid / f"seed-{seed}/validation_predictions.parquet") for seed in SEEDS)
    return ordinal(feed, item, 2 * base_sum + sid_sum)


def score(sources, raw, r02, sid, sid_cache, receipts=None):
    expected, meta, r02_rank, base_ndcg, incumbent, hashes = load_reference(raw, r02, sid_cache)
    feed, item, target = (expected[k].to_numpy() for k in (*KEYS, "target"))
    gate = meta["sid_active"].to_numpy()
    lengths = meta["n_candidates"].to_numpy()
    branch_active = np.repeat(gate, lengths)
    effective_sid = np.where(branch_active, sid_ranks(r02, sid, expected, r02_rank, hashes), r02_rank)
    metrics = {
        "r02": rank_metrics(feed, target, r02_rank, lengths),
        "sid": rank_metrics(feed, target, effective_sid, lengths),
    }
    np.testing.assert_allclose(metrics["r02"][0], base_ndcg, rtol=0, atol=1e-12)
    np.testing.assert_allclose(metrics["sid"][0], incumbent, rtol=0, atol=1e-12)
    contrasts = {}
    predictions, initial = {}, {}
    for key, path in sources.items():
        seed, arm, stage = key
        name = f"{arm}_{stage}_{seed}"
        predictions[key] = load_prediction(path, expected)
        hashes[name] = digest(path)
        ranks = ordinal(feed, item, predictions[key]["score"].to_numpy())
        metrics[name] = rank_metrics(feed, target, ranks, lengths)
    for seed in SEEDS:
        a, b = [predictions[seed, arm, "init"]["score"].to_numpy() for arm in ARMS]
        initial[str(seed)] = {
            "max_abs_logit_difference": float(np.max(np.abs(a - b))),
            "different_candidate_ranks": int(np.count_nonzero(ordinal(feed, item, a) != ordinal(feed, item, b))),
            "candidates": len(a), "feeds": len(meta),
        }
        for stage in STAGES:
            contrasts[f"wide_{stage}_vs_narrow_{stage}_{seed}"] = (f"wide_{stage}_{seed}", f"narrow_{stage}_{seed}")
        if receipts is not None:
            equal_fields(receipts["seeds"][str(seed)]["initial"], initial[str(seed)], f"initial forecasts for {seed}")
            np.testing.assert_allclose(a, b, atol=2e-5, rtol=1e-5)
    for stage in STAGES:
        for arm in ARMS:
            name = f"{arm}_{stage}"
            ensemble = independent_ensemble([predictions[seed, arm, stage] for seed in SEEDS])
            metrics[name] = rank_metrics(feed, target, ensemble, lengths)
            mix = ordinal(feed, item, 3 * r02_rank + ensemble)
            gated = np.where(branch_active, effective_sid, mix)
            metrics[f"preserve_sid_{name}"] = rank_metrics(feed, target, gated, lengths)
            contrasts[f"{name}_vs_r02"] = (name, "r02")
            contrasts[f"preserve_sid_{name}_vs_sid"] = (f"preserve_sid_{name}", "sid")
        contrasts[f"wide_{stage}_vs_narrow_{stage}"] = (f"wide_{stage}", f"narrow_{stage}")
        contrasts[f"preserve_sid_wide_{stage}_vs_preserve_sid_narrow_{stage}"] = (
            f"preserve_sid_wide_{stage}", f"preserve_sid_narrow_{stage}",
        )
    changes = (("P", "init"), ("R", "P"), ("R", "init"))
    for arm in ARMS:
        for after, before in changes:
            for prefix in ("", "preserve_sid_"):
                a, b = f"{prefix}{arm}_{after}", f"{prefix}{arm}_{before}"
                contrasts[f"{a}_vs_{b}"] = (a, b)
    difference_of_differences = {}
    for after, before in changes:
        for prefix in ("", "preserve_sid_"):
            label = f"{prefix}width_differential_{after}_over_{before}"
            wide_a, wide_b = (metrics[f"{prefix}wide_{stage}"] for stage in (after, before))
            narrow_a, narrow_b = (metrics[f"{prefix}narrow_{stage}"] for stage in (after, before))
            difference_of_differences[label] = tuple((a - b) - (c - d)
                                                        for a, b, c, d in zip(wide_a, wide_b, narrow_a, narrow_b))
    per_feed = meta.with_columns(
        [pl.Series(f"{name}_ndcg", value[0]) for name, value in metrics.items()] +
        [pl.Series(f"{name}_top1", value[1].astype(bool)) for name, value in metrics.items()]
    )
    clusters = meta["user_cluster"].to_numpy()
    early = meta["tuning"].to_numpy()
    waves = {}
    for wave, selected in (("early", early), ("late", ~early)):
        rows = np.repeat(selected, lengths)
        for name, rank in (("r02", r02_rank), ("sid", effective_sid)):
            official = ranking_metrics(feed[rows], target[rows], rank[rows])["ndcg"]
            np.testing.assert_allclose(official, metrics[name][0][selected].mean(), rtol=0, atol=1e-12)
        diffs = {name: tuple(i - j for i, j in zip(metrics[a], metrics[b])) for name, (a, b) in contrasts.items()}
        diffs.update(difference_of_differences)
        evaluated = {}
        for name, (ndcg, top1) in diffs.items():
            top1_ci = paired_bootstrap(top1[selected], clusters[selected])
            top1_ci["delta_accuracy"] = top1_ci.pop("delta_ndcg")
            evaluated[name] = {"ndcg": paired_bootstrap(ndcg[selected], clusters[selected]), "top1": top1_ci}
        waves[wave] = {
            "feeds": int(selected.sum()), "sid_active_feeds": int((selected & gate).sum()),
            "ndcg": {name: float(value[0][selected].mean()) for name, value in metrics.items()},
            "top1": {name: float(value[1][selected].mean()) for name, value in metrics.items()},
            "contrasts": evaluated,
        }
    report = {
        "state": "scored_width_pilot" if receipts is not None else "scored_archive_fixture",
        "seeds": list(SEEDS), "held_feeds": len(meta), "held_candidates": len(expected),
        "evaluation_primary": "late wide_R_vs_narrow_R direct",
        "sid_gate": [51, 119], "entrant_rank_weight": 0.25,
        "source_sha256": hashes, "initial": initial, "training_receipts": receipts,
        "validation": waves,
        "limitations": [
            "Early and late chronological cohorts have been inspected in previous experiments.",
            "User-cluster bootstrap holds the two training seeds fixed.",
            "Width and the optimization dynamics of the expanded parameterization change together.",
        ],
    }
    return report, per_feed


def verify_fixture(coverage, p0, raw, r02, sid, sid_cache):
    # This fixture uses old coverage runs for scoring and performs no width-returned training audit.
    sources = {
        (seed, arm, stage): p0 / f"p0-{seed}.parquet" if stage == "init"
        else coverage / f"seed-{seed}" / ("wide" if arm == "wide" else "repeat") / f"validation-{stage}.parquet"
        for seed in SEEDS for arm in ARMS for stage in STAGES
    }
    report, per_feed = score(sources, raw, r02, sid, sid_cache)
    archived = read_json(coverage / "comparison/report.json")["validation"]
    old_per_feed = pl.read_parquet(coverage / "comparison/per_feed.parquet")
    if not per_feed.select("feed_id", "tuning", "sid_active").equals(old_per_feed.select("feed_id", "tuning", "sid_active")):
        raise ValueError("Archive fixture cohort differs")
    mappings = {"r02": "r02", "sid": "sid"}
    for stage in ("P", "R"):
        for prefix in ("", "preserve_sid_"):
            for arm, old in (("wide", "wide"), ("narrow", "repeat")):
                mappings[f"{prefix}{arm}_{stage}"] = f"{prefix}{old}_{stage}"
        for seed in SEEDS:
            for arm, old in (("wide", "wide"), ("narrow", "repeat")):
                mappings[f"{arm}_{stage}_{seed}"] = f"{old}_{stage}_{seed}"
    for name, old_name in mappings.items():
        np.testing.assert_array_equal(per_feed[f"{name}_ndcg"], old_per_feed[old_name])
    for wave in ("early", "late"):
        for name, old_name in mappings.items():
            np.testing.assert_allclose(report["validation"][wave]["ndcg"][name], archived[wave]["ndcg"][old_name], atol=1e-12, rtol=0)
        for stage in ("P", "R"):
            for prefix in ("", "preserve_sid_"):
                old = f"{prefix}wide_{stage}_vs_{prefix}repeat_{stage}"
                new = f"{prefix}wide_{stage}_vs_{prefix}narrow_{stage}"
                actual = report["validation"][wave]["contrasts"][new]["ndcg"]
                if actual != archived[wave]["comparisons"][old]:
                    raise ValueError(f"Archive fixture paired intervals differ in {wave}/{new}")
    report["fixture"] = {
        "archived_report_sha256": digest(coverage / "comparison/report.json"),
        "archived_per_feed_sha256": digest(coverage / "comparison/per_feed.parquet"),
        "per_feed_ndcg_exact_variants": len(mappings), "paired_intervals_exact_contrasts": 8,
    }
    return report, per_feed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--runs", type=Path, help="Root with the downloaded width predictions and receipts")
    source.add_argument("--fixture", action="store_true", help="Replay the archived coverage run instead")
    parser.add_argument("--output", type=Path, required=True, help="Output report JSON")
    parser.add_argument("--per-feed", type=Path, help="Optional per-feed prediction metrics")
    parser.add_argument("--raw-val", type=Path, default=VAL)
    parser.add_argument("--r02", type=Path, default=R02)
    parser.add_argument("--sid", type=Path, default=SID_PREDICTIONS)
    parser.add_argument("--sid-cache", type=Path, default=SID_CACHE)
    parser.add_argument("--coverage", type=Path, default=COVERAGE)
    parser.add_argument("--p0", type=Path, default=P0)
    args = parser.parse_args()
    refs = args.raw_val, args.r02, args.sid, args.sid_cache
    if args.fixture:
        report, per_feed = verify_fixture(args.coverage, args.p0, *refs)
    else:
        receipts = audit_training(args.runs, args.raw_val, args.r02, args.coverage)
        report, per_feed = score(sources_for(args.runs), *refs, receipts)
    if args.per_feed:
        per_feed.write_parquet(args.per_feed)
        report["per_feed_sha256"] = digest(args.per_feed)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({wave: value["contrasts"]["wide_R_vs_narrow_R"]
                      for wave, value in report["validation"].items()}, indent=2))
