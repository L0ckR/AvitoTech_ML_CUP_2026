"""Recalculate heldout NDCG and audit both randomized fit endpoints from downloaded output."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from experiments.target_039.randomized_refit.replay import (
    ARMS, BATCH, KEYS, SEEDS, SID, array_sha, check_predictions, rank_ensemble,
    raw_inputs, sha, statistics, values_ndcg,
)

SHORT, LONG = 472, 752
IMPRS = Path("/tmp/avito-model-plan/real_val/impressions")
ORIGINAL = Path("/tmp/avito-fulltrain/results/train-r02")
PREVIOUS = Path("/tmp/avito-fulltrain/target-039-results/randomized-refit-039/runs")


def expected_order(meta, arm, seed):
    times = meta["timestamp"].to_numpy()
    pool = np.flatnonzero(times <= ARMS["expanded"][0])
    cutoff, count = ARMS[arm]
    rng = np.random.default_rng(seed)
    chunks = []
    for remaining in range(LONG * BATCH, 0, -count):
        permuted = rng.permutation(pool)
        chunks.append(permuted[times[permuted] <= cutoff][:remaining])
    return np.concatenate(chunks), [len(x) for x in chunks]


def audit(remote, build, ordered, labels, arm, seed):
    folder = remote / "runs" / arm / f"seed-{seed}"
    receipt = json.loads((folder / "run.json").read_text())
    path = folder / "fit-occurrences.parquet"
    indices, long_passes = expected_order(ordered, arm, seed)
    visits = ordered[indices].select("feed_id", "timestamp")
    common_rng = array_sha(seed * 100_000 + np.arange(1, LONG + 1))
    short_full, short_last = divmod(SHORT * BATCH, ARMS[arm][1])
    short_passes = [ARMS[arm][1]] * short_full + ([short_last] if short_last else [])
    expected = {
        "state": "completed", "smoke": False, "arm": arm, "seed": seed,
        "actual_steps": LONG, "planned_steps": LONG, "actual_lr": 0.0001, "dtype": "float32",
        "observed_feeds": LONG * BATCH, "unique_fit_feeds": ARMS[arm][1],
        "planned_dropout_seed_sha256": common_rng, "applied_dropout_seed_sha256": common_rng,
        "anchor_sha256": build["anchors"][str(seed)], "suffix_sha256": build["suffix_label_sha256"],
        "ordered_feed_sha256": array_sha(visits["feed_id"].to_numpy()), "visit_file_sha256": sha(path),
        "short_pass_sizes": short_passes, "long_pass_sizes": long_passes,
    }
    mismatch = [key for key, value in expected.items() if receipt.get(key) != value]
    if mismatch or not pl.read_parquet(path).equals(visits) or set(visits["feed_id"]) & set(labels["feed_id"]):
        raise ValueError(f"Wrong data or budget for {arm}/{seed}, fields {mismatch}")
    previous = PREVIOUS / arm / f"seed-{seed}"
    old = json.loads((previous / "run.json").read_text())
    prefix = visits.head(SHORT * BATCH)
    if (
        not prefix.equals(pl.read_parquet(previous / "fit-occurrences.parquet").select(visits.columns))
        or old["checkpoint_before_sha256"] != receipt["checkpoint_before_sha256"]
    ):
        raise ValueError("The extended fit does not reproduce the archived prefix and anchor")
    models = {}
    for step in (SHORT, LONG):
        scores_path = folder / f"scores-{step}.parquet"
        entry = receipt["snapshots"][str(step)]
        if entry["scores_sha256"] != sha(scores_path) or entry["label_sha256"] != expected["suffix_sha256"]:
            raise ValueError(f"Wrong endpoint scores or labels at step {step}")
        models[step] = check_predictions(scores_path, labels)
    if receipt["snapshots"][str(LONG)]["weights_sha256"] != receipt["checkpoint_after_sha256"]:
        raise ValueError("The long score did not use the final weights")
    if receipt["snapshots"][str(SHORT)]["weights_sha256"] == receipt["checkpoint_after_sha256"]:
        raise ValueError("Weights did not change after extended training")
    previous_scores = check_predictions(previous / "validation_predictions.parquet", labels)
    receipt["short_replay_check"] = {
        "weights_bit_exact": old["checkpoint_after_sha256"] == receipt["snapshots"][str(SHORT)]["weights_sha256"],
        "max_abs_delta_logit": float(abs(previous_scores - models[SHORT]).max()),
    }
    return receipt, models, previous_scores


def run(remote, script, inputs):
    sources = ast.literal_eval(ast.parse(script.read_text()).body[0].value)
    expected_sha = {name: hashlib.sha256(content.encode()).hexdigest() for name, content in sources.items()}
    if (
        json.loads((remote / "run-status.json").read_text())["state"] != "completed"
        or json.loads((remote / "source-hashes.json").read_text()) != expected_sha
    ):
        raise ValueError("Require a complete run from the audited software bundle")
    build = json.loads(sources["build.json"])
    ordered, labels, meta, slices = raw_inputs(inputs)
    y = labels["target"].to_numpy()
    if build["suffix_label_sha256"] != array_sha(labels.select(*KEYS, "target").to_numpy()):
        raise ValueError("Wrong official heldout labels")
    if sha(ORIGINAL / "campaign.json") != build["campaign_sha256"]:
        raise ValueError("Expected the pinned r02 archive")
    for seed in SEEDS:
        if sha(ORIGINAL / f"seed-{seed}/pretrained.pt") != build["anchors"][str(seed)]:
            raise ValueError("Expected the pinned local checkpoint")
    shared_users = ordered.filter((pl.col("timestamp") <= ARMS["expanded"][0]) & (pl.col("user_id") > 0))["user_id"].unique()
    disjoint = ~meta["user_id"].is_in(shared_users.implode()).to_numpy()
    cached = (
        pl.read_parquet(SID).with_columns(pl.col("feed_id").cast(pl.Int64))
        .join(meta.select("feed_id"), on="feed_id", how="semi").sort("feed_id")
    )
    if not cached["feed_id"].equals(meta["feed_id"]):
        raise ValueError("Missing SID baseline joins")
    gated = np.asarray([51 <= sl.stop - sl.start <= 119 for sl in slices])
    r02 = values_ndcg(check_predictions(ORIGINAL / "ensemble-validation.parquet", labels, allow_superset=True), y, slices)
    np.testing.assert_allclose(r02, cached["r02"], atol=1e-12, rtol=0)
    incumbent = np.where(gated, cached["deployment_behavioral"].to_numpy(), r02)
    traces, endpoints, old_scores = {}, {}, {}
    for arm in ARMS:
        for seed in SEEDS:
            receipt, forecasts, previous = audit(remote, build, ordered, labels, arm, seed)
            traces[f"{arm}_{seed}"] = receipt
            endpoints[arm, seed] = forecasts
            old_scores[arm, seed] = previous

    by_seed = {}
    values = {"sid_incumbent": incumbent, "r02": r02}
    for arm in ARMS:
        values[f"{arm}_archived"] = values_ndcg(rank_ensemble([old_scores[arm, s] for s in SEEDS], slices), y, slices)
        for step in (SHORT, LONG):
            scores = [endpoints[arm, seed][step] for seed in SEEDS]
            direct = values_ndcg(rank_ensemble(scores, slices), y, slices)
            values[f"{arm}_{step}"] = direct
            values[f"{arm}_{step}_sid"] = np.where(gated, incumbent, direct)
            for seed, score in zip(SEEDS, scores):
                by_seed[arm, step, seed] = values_ndcg(score, y, slices)
    comparisons = {
        "matched_passes": ("control_472", "expanded_752"),
        "matched_steps_752": ("control_752", "expanded_752"),
        "matched_steps_472": ("control_472", "expanded_472"),
        "more_steps_expanded": ("expanded_472", "expanded_752"),
        "more_steps_control": ("control_472", "control_752"),
        "expanded_752_vs_incumbent": ("sid_incumbent", "expanded_752_sid"),
        "control_472_replay": ("control_archived", "control_472"),
        "expanded_472_replay": ("expanded_archived", "expanded_472"),
    }
    groups = meta["user_cluster"].to_numpy()
    ordinary = {key: statistics(values[a], values[b], groups) for key, (a, b) in comparisons.items()}
    preserved = {
        key: statistics(values[a + "_sid"], values[b + "_sid"], groups)
        for key, (a, b) in comparisons.items() if all(n + "_sid" in values for n in (a, b))
    }
    old_delta = values["expanded_archived"] - values["control_archived"]
    clusters, index = np.unique(groups, return_inverse=True)
    cluster_residuals = np.bincount(index, weights=old_delta - old_delta.mean())
    standard_error = np.linalg.norm(cluster_residuals) * np.sqrt(len(clusters) / (len(clusters) - 1)) / len(old_delta)
    return {
        "script_sha256": sha(script), "held_feeds": len(meta), "held_rows": len(labels),
        "shared_known_user_held_feeds": int((~disjoint).sum()),
        "sid_active_feeds": int(gated.sum()), "audits": traces,
        "direct": ordinary, "preserve_sid": preserved,
        "original_pilot_precision": {
            "cluster_standard_error": float(standard_error),
            "approximate_min_detectable_delta_two_sided_5pct_80pct_power": float(2.801585 * standard_error),
        },
        "primary_disjoint_user": statistics(values["control_472"][disjoint], values["expanded_752"][disjoint], groups[disjoint]),
        "primary_per_seed": {
            str(seed): statistics(by_seed["control", SHORT, seed], by_seed["expanded", LONG, seed], groups)
            for seed in SEEDS
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("remote", type=Path)
    parser.add_argument("script", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--impressions", type=Path, default=IMPRS)
    args = parser.parse_args()
    report = run(args.remote, args.script, args.impressions)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["direct"], indent=2))
