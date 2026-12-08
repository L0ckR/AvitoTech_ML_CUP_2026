"""Independently audit and score the matched width-by-production-coverage trial."""

import argparse
import hashlib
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
from experiments.target_039.production_coverage.full_compare import (
    R02_SHA256, SID_SHA256, load_prediction, load_reference,
)
from experiments.target_039.production_coverage.full_stage import make_plans
from experiments.target_039.production_coverage.plan import INVENTORY, read_metadata
from experiments.target_039.wide_ranker.replay import (
    COVERAGE, PARAMETERS, PRIOR_SHA, R02, SEEDS, SID_CACHE, SID_PREDICTIONS, VAL, WIDTHS,
    audit_checkpoint, equal_fields, rank_metrics, read_json, schedule_hash, sid_ranks,
)
from neural_train import FIT_END, TUNE_END

V1 = Path("/tmp/avito-width-paired-v1")
RATES = Path("/tmp/avito-width-rates-v1")
WIDTHS_IN_ORDER = ("narrow", "wide")
COVERAGES = ("diverse", "repeat")
CELLS = tuple(f"{width}_{coverage}" for width in WIDTHS_IN_ORDER for coverage in COVERAGES)
COMMON = tuple(f"{width}_common" for width in WIDTHS_IN_ORDER)
STAGES = ("P", "R")
ENDPOINTS = {**dict.fromkeys(CELLS, STAGES), **dict.fromkeys(COMMON, ("P65k", "R65k"))}
MATCHED = (
    ("wide_diverse", "wide_repeat"),
    ("narrow_diverse", "narrow_repeat"),
    ("wide_diverse", "narrow_diverse"),
    ("wide_repeat", "narrow_repeat"),
)
INTERACTION = "width_x_coverage"
EXPOSURES = 262_144
BATCH_SIZE = 64
R_EPOCHS = 2
PREFIX_UPDATES = EXPOSURES // 4 // BATCH_SIZE
P_UPDATES = EXPOSURES // BATCH_SIZE
R_UPDATES = 236
LEARNING_RATES = {"narrow": 1e-4, "wide": 5.5e-5}
R_MULTIPLIERS = {"narrow": 1.0, "wide": .55}
PRODUCTION_MEMBERS = ("common-fit-ids.npz", "production-fit-ids.npz")
RANDOMIZED_MEMBERS = ("randomized-fit-ids.npz",)


def sealed(path, sha):
    if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise ValueError(f"Malformed expected hash for {path}")
    if digest(path) != sha:
        raise ValueError(f"Output hash differs from its receipt at {path}")
    return path


def archived_predictions(width, coverage, rates):
    folders = {"v1": width, "coverage": coverage, "rate": rates}
    aliases = {
        "v1_narrow": ("v1", "narrow", STAGES),
        "v1_wide": ("v1", "wide", STAGES),
        "coverage_diverse": ("coverage", "wide", STAGES),
        "coverage_repeat": ("coverage", "repeat", STAGES),
        "coverage_randomized_only": ("coverage", "r_only", ("R",)),
        "v1_wide_r55": ("rate", "scaled_55", ("R",)),
    }
    receipts, hashes = {}, {}
    for name, receipt in (("v1", "width-execution.json"), ("coverage", "coverage-execution.json"),
                          ("rate", "rate-execution.json")):
        path = folders[name] / receipt
        if name == "rate" and not path.is_file():
            continue
        receipts[name] = read_json(path)
        equal_fields(receipts[name], {"state": "completed"}, str(path))
        hashes[name] = digest(path)
    if "rate" in receipts:
        equal_fields(receipts["rate"], {"source_execution_sha256": hashes["v1"]}, "Archived R-rate execution")
    paths = {}
    for name, (source, arm, stages) in aliases.items():
        if source not in receipts:
            continue
        for seed in SEEDS:
            for stage in stages:
                relative = f"{arm}/validation-{stage}.parquet"
                paths[seed, f"{name}_{stage}"] = sealed(
                    folders[source] / f"seed-{seed}" / relative,
                    receipts[source]["seeds"][str(seed)]["files"][relative],
                )
    return paths, receipts, hashes


def paired_metrics(delta_ndcg, delta_top1, take, users):
    ndcg = paired_bootstrap(delta_ndcg[take], users[take])
    top1 = paired_bootstrap(delta_top1[take], users[take])
    top1["delta_accuracy"] = top1.pop("delta_ndcg")
    return {"ndcg": ndcg, "top1": top1}


def measure(paths, raw_val, r02, sid, sid_cache):
    expected, meta, baseline_rank, baseline_ndcg, incumbent, hashes = load_reference(raw_val, r02, sid_cache)
    feed, item, label = (expected[key].to_numpy() for key in (*KEYS, "target"))
    lengths = meta["n_candidates"].to_numpy().astype(np.int64)
    gate = meta["sid_active"].to_numpy()
    gated_rows = np.repeat(gate, lengths)
    effective_sid = np.where(gated_rows, sid_ranks(r02, sid, expected, baseline_rank, hashes), baseline_rank)
    metrics = {
        "r02": rank_metrics(feed, label, baseline_rank, lengths),
        "sid": rank_metrics(feed, label, effective_sid, lengths),
    }
    np.testing.assert_allclose(metrics["r02"][0], baseline_ndcg, rtol=0, atol=1e-12)
    np.testing.assert_allclose(metrics["sid"][0], incumbent, rtol=0, atol=1e-12)

    def record(name, ranks, include_blend):
        metrics[name] = rank_metrics(feed, label, ranks, lengths)
        if include_blend:
            blend = ordinal(feed, item, 3 * baseline_rank + ranks)
            metrics[f"preserve_sid_{name}"] = rank_metrics(feed, label, np.where(gated_rows, effective_sid, blend), lengths)

    for name in sorted({name for _, name in paths}):
        frames = []
        for seed in SEEDS:
            path = paths[seed, name]
            frame = load_prediction(path, expected)
            hashes[f"{name}_{seed}"] = digest(path)
            record(f"{name}_{seed}", ordinal(feed, item, frame["score"].to_numpy()), include_blend=False)
            frames.append(frame)
        record(name, independent_ensemble(frames), include_blend=True)

    comparisons, effects = {}, {}

    def compare(a, b, name=None):
        comparisons[name or f"{a}_vs_{b}"] = tuple(x - y for x, y in zip(metrics[a], metrics[b], strict=True))

    for stage in STAGES:
        for prefix, suffix in (("", ""), ("preserve_sid_", ""), *(("", f"_{seed}") for seed in SEEDS)):
            def arm(cell):
                return f"{prefix}{cell}_{stage}{suffix}"

            for a, b in MATCHED:
                compare(arm(a), arm(b))
            effect = tuple(
                a - b for a, b in zip(
                    comparisons[f"{arm('wide_diverse')}_vs_{arm('wide_repeat')}"],
                    comparisons[f"{arm('narrow_diverse')}_vs_{arm('narrow_repeat')}"], strict=True,
                )
            )
            effects[f"{prefix}{INTERACTION}_{stage}{suffix}"] = effect
        for cell in CELLS:
            name = f"{cell}_{stage}"
            width, coverage = cell.split("_")
            compare(name, "r02")
            compare(f"preserve_sid_{name}", "sid")
            for control in (f"{width}_common_{stage}65k", f"v1_{width}_{stage}", f"coverage_{coverage}_{stage}",
                            "v1_wide_r55_R" if width == "wide" and stage == "R" else None):
                if control in metrics:
                    compare(name, control)
                    compare(f"preserve_sid_{name}", f"preserve_sid_{control}")
        common_stage = f"{stage}65k"
        a, b = (f"{cell}_{common_stage}" for cell in reversed(COMMON))
        compare(a, b)
        compare(f"preserve_sid_{a}", f"preserve_sid_{b}")
        for width in WIDTHS_IN_ORDER:
            name, control = f"{width}_common_{common_stage}", f"v1_{width}_{stage}"
            compare(name, control)
            compare(f"preserve_sid_{name}", f"preserve_sid_{control}")
            compare(f"preserve_sid_{name}", "sid")
    for name in sorted({name for _, name in paths if name.startswith(("v1_", "coverage_"))}):
        compare(f"preserve_sid_{name}", "sid")

    early = meta["tuning"].to_numpy()
    users = meta["user_cluster"].to_numpy()
    waves = {}
    for wave, take in (("early", early), ("late", ~early)):
        waves[wave] = {
            "feeds": int(take.sum()), "sid_active_feeds": int((take & gate).sum()),
            "ndcg": {name: float(values[0][take].mean()) for name, values in metrics.items()},
            "top1": {name: float(values[1][take].mean()) for name, values in metrics.items()},
            "interactions": {
                name: paired_metrics(*values, take, users) for name, values in effects.items()
            },
            "comparisons": {
                name: paired_metrics(*values, take, users)
                for name, values in comparisons.items()
            },
        }
    per_feed = meta.with_columns(
        [pl.Series(f"{name}_ndcg", values[0]) for name, values in {**metrics, **effects}.items()]
        + [pl.Series(f"{name}_top1", values[1].astype(bool)) for name, values in metrics.items()]
        + [pl.Series(f"{name}_top1", values[1]) for name, values in effects.items()]
    )
    return {
        "held_feeds": len(meta), "held_candidates": len(expected),
        "fit_end": FIT_END, "tune_end": TUNE_END,
        "primary": f"late {INTERACTION}_R two-seed direct NDCG",
        "r02_rank_weight": .75, "sid_preserved_candidate_counts": [51, 119],
        "source_sha256": hashes, "validation": waves,
        "limitations": [
            "The chronological holdout has been used by previous experiments.",
            "Paired user bootstrap intervals condition on the two trained seeds.",
            "The wider arm uses a prespecified 0.55 learning-rate multiplier.",
        ],
    }, per_feed


def production_reference(inventory_path, raw_val, preflight_path):
    inventory = read_json(inventory_path)
    if len(inventory) != 62:
        raise ValueError("Expected all 62 independently checked production shards")
    raw_paths = {name: Path(record["path"]) for name, record in inventory.items()}
    metadata = read_metadata(raw_paths)
    val = (
        pl.scan_parquet(sorted((raw_val / "impressions").glob("*.parquet")))
        .select("feed_id", "user_id", "timestamp").collect()
    )
    last_production = metadata["timestamp"].max()
    first_randomized = val["timestamp"].min()
    if last_production >= first_randomized:
        raise ValueError("Production source overlaps the first randomized feed")
    held_users = val.filter((pl.col("timestamp") > FIT_END) & (pl.col("user_id") > 0))["user_id"].unique()
    blocked = (
        pl.scan_parquet(list(raw_paths.values())).filter(pl.col("user_id").is_in(held_users.implode()))
        .select("feed_id").collect()
    )
    eligible = (
        metadata.join(blocked, how="anti", on="feed_id")
        .sort("part", "feed_index")
        .with_columns((pl.col("part").rank("dense") - 1).alias("part_index"))
    )
    _, plans, expected = make_plans(eligible, SEEDS, EXPOSURES, BATCH_SIZE)
    preflight = read_json(preflight_path)
    expected["known_held_user_feeds_excluded"] = len(metadata) - len(eligible)
    equal_fields(preflight, expected, str(preflight_path))
    rows = eligible.sort("feed_id")
    feed_ids = rows["feed_id"].to_numpy()
    for seed, plan in plans.items():
        ids = plan["wide"]
        prefix_hash = schedule_hash(ids[:PREFIX_UPDATES])
        equal_fields(preflight["seeds"][str(seed)], {
            **plan["audit"], "common_schedule_sha256": prefix_hash,
        }, f"Independent production plan for seed {seed}")
        plan["common_schedule_sha256"] = prefix_hash
        prefix = rows[np.searchsorted(feed_ids, ids[:PREFIX_UPDATES].ravel())]
        plan["common_visits"] = {"candidate_visits": prefix["candidates"].sum(),
                                 "positive_visits": prefix["positives"].sum()}
    chronology = {
        "last_production_timestamp": last_production, "first_randomized_timestamp": first_randomized,
        "inventory_sha256": digest(inventory_path), "preflight_sha256": digest(preflight_path),
    }
    crc32 = {f"train/impressions/{name}": record["crc32"] for name, record in inventory.items()}
    return plans, expected, chronology, crc32


def check_id_archive(path, expected):
    with np.load(path, allow_pickle=False) as arrays:
        if set(arrays.files) != set(expected):
            raise ValueError(f"Unexpected arrays in {path}")
        hashes = {}
        for key, official in expected.items():
            observed = arrays[key]
            if observed.dtype.kind != "i" or observed.shape != official.shape:
                raise ValueError(f"Unexpected feed identifier array at {path}:{key}")
            np.testing.assert_array_equal(observed, official, err_msg=f"Observed feed schedule differs at {path}:{key}")
            hashes[key] = schedule_hash(observed)
    return hashes


def randomized_ids(raw_val, seed):
    # Reconstruct order from official raw impressions and the chronological user exclusion.
    roster = (
        pl.scan_parquet(sorted((raw_val / "impressions").glob("*.parquet")))
        .select("feed_id", "timestamp", "user_id", pl.col("item_id").list.len().alias("length"))
        .sort("timestamp", "feed_id").collect()
    )
    feed, times, users, widths = (roster[key].to_numpy() for key in roster.columns)
    held = times > FIT_END
    eligible = np.flatnonzero(~held & ((users <= 0) | ~np.isin(users, users[held])))
    if len(eligible) != 7_533:
        raise ValueError("Official randomized fit census differs from the trial")
    rng = np.random.default_rng(seed)
    epochs = []
    for _ in range(R_EPOCHS):
        cohort = rng.permutation(eligible)
        cohort = cohort[np.argsort(widths[cohort] // 32, kind="stable")]
        batches = np.split(cohort, np.arange(BATCH_SIZE, len(cohort), BATCH_SIZE))
        epochs.append(feed[np.concatenate([batches[index] for index in rng.permutation(len(batches))])])
    return np.stack(epochs)


def staged_output_paths(prefix, files, stage_paths, anchor_path, prediction_paths, seed):
    required = {*PRODUCTION_MEMBERS, *RANDOMIZED_MEMBERS, "common.json", "production.json", "fork-state.pt"}
    for arm, stages in ENDPOINTS.items():
        for stage in stages:
            relative = f"{arm}/validation-{stage}.parquet"
            required.add(relative)
            prediction_paths[seed, f"{arm}_{stage}"] = sealed(prefix / relative, files[relative])
            required.add(f"{arm}/model-{stage}.pt")
    if set(files) != required:
        raise ValueError(f"Incomplete or unexpected artifact list at {prefix}")
    local_checkpoints = []
    archive = None
    for arm, stages in ENDPOINTS.items():
        for stage in stages:
            relative = f"{arm}/model-{stage}.pt"
            checkpoint = prefix / relative
            sha = files[relative]
            if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                raise ValueError(f"Malformed saved checkpoint digest for {checkpoint}")
            if checkpoint.is_file():
                import torch
                if archive is None:
                    archive = torch.load(anchor_path, map_location="cpu", weights_only=True)
                sealed(checkpoint, sha)
                audit_checkpoint(checkpoint, arm.split("_")[0], stage, 0 if stage.startswith("P") else R_EPOCHS, archive)
                local_checkpoints.append(relative)
    if stage_paths != {
        name: sha for name, sha in files.items()
        if "-R" not in name and name not in {*RANDOMIZED_MEMBERS, "production.json"}
    }:
        raise ValueError(f"Production artifacts changed between receipts at {prefix}")
    for member in (*PRODUCTION_MEMBERS, *RANDOMIZED_MEMBERS, "common.json", "production.json"):
        sealed(prefix / member, files[member])
    if (prefix / "fork-state.pt").is_file():
        sealed(prefix / "fork-state.pt", files["fork-state.pt"])
        local_checkpoints.append("fork-state.pt")
    return local_checkpoints


def check_production_logs(common, production, plan, seed):
    audit = plan["audit"]
    prefix_hash = plan["common_schedule_sha256"]
    equal_fields(common, {
        "state": "completed", "seed": seed, "common_prefix_updates": PREFIX_UPDATES,
        "feed_visits": EXPOSURES // 4, "schedule_sha256": prefix_hash,
        "initial_audit_held_feeds": 16, "optimizer_steps": dict.fromkeys(WIDTHS, PREFIX_UPDATES),
    }, f"Common production, seed {seed}")
    gap = common["initial_max_abs_logit_difference"]
    if not np.isfinite(gap) or not 0 <= gap <= 5e-5:
        raise ValueError(f"Unexpected function preservation error for seed {seed}: {gap}")
    continuation_updates = P_UPDATES - PREFIX_UPDATES
    equal_fields(production, {
        "common_prefix_updates": PREFIX_UPDATES, "continuation_updates": continuation_updates,
        "updates": P_UPDATES, "common_prefix_schedule_sha256": prefix_hash,
        "schedule_sha256": {"diverse": audit["wide_schedule_sha256"], "repeat": audit["repeat_schedule_sha256"]},
        "optimizer_steps": dict.fromkeys(CELLS, P_UPDATES),
        "feed_visits": dict.fromkeys(COVERAGES, EXPOSURES),
        "unique_feeds": {"diverse": EXPOSURES, "repeat": EXPOSURES // 4},
        "candidate_visits": dict.fromkeys(COVERAGES, audit["candidate_exposures_per_arm"]),
        "positive_visits": dict.fromkeys(COVERAGES, audit["positive_exposures_per_arm"]),
        "position_frozen": True, "fork_rng_sha256": common["initial_rng_sha256"], "common": common["training"],
    }, f"Continued production, seed {seed}")
    for trace, budget, arms in ((common["training"], PREFIX_UPDATES, WIDTHS),
                                (production["continuation"], continuation_updates, CELLS)):
        equal_fields(trace, {"updates": budget}, f"Production phase budget, seed {seed}")
        if set(trace["mean_listnet"]) != set(arms) or not all(np.isfinite(value) for value in trace["mean_listnet"].values()):
            raise ValueError(f"Missing or invalid per-arm losses for seed {seed}")
        if not isinstance(trace["overflow_retries"], int) or trace["overflow_retries"] < 0:
            raise ValueError(f"Bad overflow counter for seed {seed}")
    retries = common["training"]["overflow_retries"] + production["continuation"]["overflow_retries"]
    equal_fields(production, {"overflow_retries": retries}, f"Production retries, seed {seed}")
    for metric, prefix_count in plan["common_visits"].items():
        equal_fields(common["training"], {metric: {"common": prefix_count}}, f"Common exposure count, seed {seed}")
        continuation_count = next(iter(production[metric].values())) - prefix_count
        equal_fields(production["continuation"], {metric: dict.fromkeys(COVERAGES, continuation_count)},
                     f"Matched continuation exposure count, seed {seed}")
    if set(production["fork_audit"]) != set(WIDTHS):
        raise ValueError(f"Missing width fork audit for seed {seed}")
    for width, fork in production["fork_audit"].items():
        equal_fields(fork, {"step": PREFIX_UPDATES}, f"{width} optimizer fork, seed {seed}")
        for kind in ("model_sha256", "optimizer_sha256"):
            sha = fork[kind]
            if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                raise ValueError(f"Invalid {width} fork digest for seed {seed}")


def check_randomized_logs(trace, visits, parent, files, seed):
    schedule = {
        "fit_feeds": visits.shape[1], "feed_visits": visits.size,
        "schedule_sha256": schedule_hash(visits),
        "epoch_schedule_sha256": [schedule_hash(epoch) for epoch in visits],
    }
    arms = (*COMMON, *CELLS)
    equal_fields(parent, schedule, f"Archived randomized schedule, seed {seed}")
    equal_fields(trace, {
        **schedule, "updates": R_UPDATES, "optimizer_steps": dict.fromkeys(arms, R_UPDATES),
    }, f"Randomized schedule, seed {seed}")
    if not isinstance(trace["overflow_retries"], int) or trace["overflow_retries"] < 0:
        raise ValueError(f"Bad randomized overflow counter for seed {seed}")
    equal_fields(trace, {"starting_checkpoint_sha256": {
        arm: files[f"{arm}/model-{'P65k' if arm in COMMON else 'P'}.pt"] for arm in arms
    }}, f"Randomized start checkpoints, seed {seed}")
    for epoch, (fresh, old) in enumerate(zip(trace["epochs"], parent["epochs"], strict=True), 1):
        equal_fields(fresh, {"epoch": epoch, "updates": R_UPDATES // R_EPOCHS, "learning_rate": old["learning_rate"]},
                     f"Randomized epoch {epoch}, seed {seed}")
        if set(fresh["lr"]) != set(arms) or set(fresh["mean_listnet"]) != set(arms):
            raise ValueError(f"Missing randomized branch logs for seed {seed}")
        for name in arms:
            width = name.split("_")[0]
            expected = old["learning_rate"] * R_MULTIPLIERS[width]
            np.testing.assert_allclose(fresh["lr"][name], expected, rtol=0, atol=1e-16)
            if not np.isfinite(fresh["mean_listnet"][name]):
                raise ValueError(f"Invalid randomized loss for {name}, seed {seed}")


def audit_training(args, archives, prediction_paths):
    plans, staging_reference, chronology, crc32 = production_reference(args.inventory, args.raw_val, args.preflight)
    parts = sorted(Path(member).name for member in crc32)
    parts_sha = hashlib.sha256((json.dumps(parts) + "\n").encode()).hexdigest()
    archived_staging = archives["v1"]["staging"]
    equal_fields(archived_staging["archive_source_crc32"], crc32, "Archived production impression CRCs")
    audited = {}
    for seed in SEEDS:
        prefix = args.runs / f"seed-{seed}"
        journal_path = prefix / "execution.json"
        final_path = prefix / "completed.json"
        seed_receipt, production, common = (read_json(prefix / name) for name in ("completed.json", "production.json", "common.json"))
        journal = read_json(journal_path)
        equal_fields(journal, {
            "state": "completed", "phase": "done", "seed": seed, "widths": WIDTHS, "parameters": PARAMETERS,
            "completed_sha256": digest(final_path),
        }, str(journal_path))
        inputs = seed_receipt["inputs"]
        parent = archives["v1"]["seeds"][str(seed)]
        anchor = args.r02 / f"seed-{seed}/pretrained.pt"
        offsets = args.r02 / f"seed-{seed}/pretrain-last.pt"
        equal_fields(parent["inputs"], {
            "source_sha256": digest(anchor), "position_archive_sha256": digest(offsets),
        }, f"Archived starting checkpoints for seed {seed}")
        equal_fields(inputs, {
            "source_sha256": digest(anchor), "position_archive_sha256": digest(offsets), "prior_sha256": PRIOR_SHA,
            "runner_sha256": digest(Path(__file__).with_name("train.py")), "parts_sha256": parts_sha,
            "reference_sha256": {"r02": R02_SHA256, "sid": SID_SHA256},
            "exposures": EXPOSURES, "batch_size": BATCH_SIZE, "r_epochs": R_EPOCHS,
            "p_learning_rates": LEARNING_RATES, "r_base_learning_rates": LEARNING_RATES,
            "r_learning_rate_multipliers": R_MULTIPLIERS,
            "symmetry_break": parent["inputs"]["symmetry_break"],
        }, f"Source checkpoints and training inputs, seed {seed}")
        if inputs["training_dtype"] not in ("torch.float16", "torch.bfloat16") or not journal.get("accelerator"):
            raise ValueError(f"Missing GPU training evidence for seed {seed}")
        equal_fields(seed_receipt, {"state": "completed", "seed": seed, "production": production["training"],
                                    "staging": production["staging"]}, str(final_path))
        equal_fields(production, {"state": "completed", "seed": seed, "inputs": inputs}, f"Production receipt, seed {seed}")
        equal_fields(common, {"inputs": inputs}, f"Common receipt, seed {seed}")
        if {name: production["files"][name] for name in common["files"]} != common["files"]:
            raise ValueError(f"Shared-prefix artifacts changed in the production receipt for seed {seed}")
        staging = seed_receipt["staging"]
        plan = plans[seed]
        equal_fields(staging, {
            **staging_reference, "raw_shards": 62, "used_shards": 62,
            **{key: archived_staging[key] for key in ("prior_map_sha256", "prior_table_sha256", "archive_source_crc32")},
            "paired_plans": {str(seed): plan["audit"]},
        }, f"Production data receipts, seed {seed}")
        check_production_logs(common, seed_receipt["production"], plan, seed)
        local = staged_output_paths(prefix, seed_receipt["files"], production["files"], anchor, prediction_paths, seed)
        check_id_archive(prefix / PRODUCTION_MEMBERS[0], {"feed_ids": plan["wide"][:PREFIX_UPDATES]})
        check_id_archive(prefix / PRODUCTION_MEMBERS[1], {"diverse": plan["wide"], "repeat": plan["repeat"]})
        visits = randomized_ids(args.raw_val, seed)
        check_id_archive(prefix / RANDOMIZED_MEMBERS[0], {"feed_ids": visits})
        check_randomized_logs(seed_receipt["randomized"], visits, parent["randomized"], seed_receipt["files"], seed)
        audited[str(seed)] = {
            "execution_sha256": digest(journal_path), "completed_sha256": digest(final_path),
            "accelerator": journal["accelerator"], "inputs": inputs, "official_production_plan": plan["audit"],
            "production": seed_receipt["production"], "randomized": seed_receipt["randomized"],
            "local_checkpoints_verified": sorted(local),
        }
    return {"chronology": chronology, "seeds": audited}


def fixture_predictions(paths):
    # Reuse sealed forecasts with a nonzero interaction: the wide volume effect is exactly zero.
    for seed in SEEDS:
        for stage in STAGES:
            for width in WIDTHS_IN_ORDER:
                paths[seed, f"{width}_common_{stage}65k"] = paths[seed, f"v1_{width}_{stage}"]
            for coverage in COVERAGES:
                paths[seed, f"narrow_{coverage}_{stage}"] = paths[seed, f"coverage_{coverage}_{stage}"]
                paths[seed, f"wide_{coverage}_{stage}"] = paths[seed, f"v1_wide_{stage}"]


def check_fixture(per_feed):
    for stage in STAGES:
        for name in (f"{INTERACTION}_{stage}", f"preserve_sid_{INTERACTION}_{stage}",
                     *(f"{INTERACTION}_{stage}_{seed}" for seed in SEEDS)):
            before, after = (
                name.replace(INTERACTION, cell) for cell in ("narrow_diverse", "narrow_repeat")
            )
            for metric in ("ndcg", "top1"):
                left, right = (per_feed[f"{member}_{metric}"].to_numpy().astype(float) for member in (before, after))
                np.testing.assert_array_equal(per_feed[f"{name}_{metric}"].to_numpy(), right - left)
        for width in WIDTHS_IN_ORDER:
            np.testing.assert_array_equal(per_feed[f"{width}_common_{stage}65k_ndcg"],
                                          per_feed[f"v1_{width}_{stage}_ndcg"])


def run(args):
    paths, archives, archive_hashes = archived_predictions(args.v1, args.coverage, args.rates)
    training = None
    if args.fixture:
        fixture_predictions(paths)
    else:
        training = audit_training(args, archives, paths)
    report, per_feed = measure(paths, args.raw_val, args.r02, args.sid, args.sid_cache)
    if args.fixture:
        check_fixture(per_feed)
    report.update(
        state="scored_archive_fixture" if args.fixture else "completed_and_independently_replayed",
        seeds=list(SEEDS), archived_execution_sha256=archive_hashes, training=training,
        evaluator_sha256=digest(Path(__file__)),
    )
    if args.per_feed:
        per_feed.write_parquet(args.per_feed)
        report["per_feed_sha256"] = digest(args.per_feed)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({
        wave: values["interactions"][f"{INTERACTION}_R"] for wave, values in report["validation"].items()
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--runs", type=Path, help="Folder containing both downloaded seed-{666,42} directories")
    source.add_argument("--fixture", action="store_true", help="Replay a nonzero test interaction on prior held predictions")
    parser.add_argument("--v1", type=Path, default=V1)
    parser.add_argument("--coverage", type=Path, default=COVERAGE)
    parser.add_argument("--rates", type=Path, default=RATES)
    parser.add_argument("--raw-val", type=Path, default=VAL)
    parser.add_argument("--r02", type=Path, default=R02)
    parser.add_argument("--sid", type=Path, default=SID_PREDICTIONS)
    parser.add_argument("--sid-cache", type=Path, default=SID_CACHE)
    parser.add_argument("--inventory", type=Path, default=INVENTORY)
    parser.add_argument("--preflight", type=Path, default=Path(__file__).with_name("schedule-preflight.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-feed", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
