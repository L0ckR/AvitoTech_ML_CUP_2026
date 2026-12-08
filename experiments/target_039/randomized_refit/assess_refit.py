"""Score matched refits on the complete untouched randomized suffix."""

import json

import numpy as np
import polars as pl

from compare import KEYS, checked_scores, digest, independent_ensemble, ordinal
from fit_refit import (
    ARM_CUTOFFS, BATCH, BUDGET, CONTROL, EXPANDED, EXPAND_END, RATE, SEEDS, STEPS, SUFFIX,
    control_flags, label_hash, make_plan, tensor_hash,
)
from neural_prepare import write_json
from pilot_assess import metrics_for, record


def official_suffix(path):
    raw = pl.scan_parquet(sorted(path.glob("*.parquet")))
    meta = raw.select("feed_id", "timestamp", "user_id").sort("timestamp", "feed_id").collect()
    _, _, suffix = control_flags(meta)
    sealed = (
        raw.filter(pl.col("timestamp") > EXPAND_END)
        .select("feed_id", "item_id", "target")
        .explode("item_id", "target")
        .with_columns(pl.col(KEYS).cast(pl.Int64), pl.col("target").cast(pl.Int8), pl.lit(False).alias("tuning"))
        .sort(KEYS).collect()
    )
    groups = meta.filter(suffix).with_columns(pl.col("feed_id").cast(pl.Int64)).sort("feed_id")
    keys = sealed.select(pl.struct(KEYS).n_unique()).item()
    if (
        groups.height != SUFFIX or keys != len(sealed) or not sealed["target"].is_in([0, 1]).all()
        or any(sealed.null_count().row(0)) or set(groups["feed_id"]) != set(sealed["feed_id"])
    ):
        raise ValueError("Official suffix completeness or labels changed")
    groups = groups.with_columns(
        pl.when(pl.col("user_id") > 0).then(pl.col("user_id").cast(pl.Int64))
        .otherwise(-pl.col("feed_id") - 1).alias("user_cluster")
    )
    return meta, sealed, groups


def audit_run(folder, meta, expected, arm, seed, anchor_sha):
    run = json.loads((folder / "run.json").read_text())
    allowed = CONTROL if arm == "control" else EXPANDED
    if (
        run["arm"] != arm or run["seed"] != seed or run["state"] != "completed"
        or run["anchor_sha256"] != anchor_sha or run["dtype"] != "float32" or run["actual_lr"] != RATE
        or run["actual_steps"] != STEPS or run["planned_steps"] != STEPS
        or (run["observed_feeds"], run["unique_fit_feeds"]) != (BUDGET, allowed)
        or run["suffix_feeds"] != SUFFIX or run["suffix_candidates"] != len(expected)
        or run["suffix_label_sha256"] != label_hash(expected)
        or run["checkpoint_before_sha256"] == run["checkpoint_after_sha256"]
        or run["planned_dropout_seed_sha256"] != run["applied_dropout_seed_sha256"]
    ):
        raise ValueError(f"Mismatching data or training budget for {arm}/{seed}")
    for file, key in (
        ("fit-occurrences.parquet", "fit_occurrences_sha256"),
        ("validation_predictions.parquet", "validation_sha256"),
        ("model.pt", "output_model_sha256"),
    ):
        if digest(folder / file) != run[key]:
            raise ValueError(f"Artifact digest changed in {arm}/{seed}/{file}")
    occurrences = pl.read_parquet(folder / "fit-occurrences.parquet")
    plan, passes, _ = make_plan(meta, arm, seed)
    expected_rows = meta[plan].select("feed_id", "timestamp")
    if (
        not occurrences.select("feed_id", "timestamp").equals(expected_rows)
        or not np.array_equal(occurrences["step"].to_numpy(), np.repeat(np.arange(1, STEPS+1), BATCH))
        or run["ordered_feed_sha256"] != tensor_hash(expected_rows["feed_id"].to_numpy())
        or run["feed_pass_sizes"] != passes
        or occurrences["timestamp"].max() > ARM_CUTOFFS[arm]
        or set(occurrences["feed_id"]).intersection(expected["feed_id"])
    ):
        raise ValueError("Actual observed IDs differ from the complete fixed plan or cross the heldout boundary")
    scores = checked_scores(folder / "validation_predictions.parquet", expected=expected, labels=True)
    return run, scores


def prior_ensemble(original, expected):
    ref = (
        pl.scan_parquet(original / "ensemble-validation.parquet")
        .with_columns(pl.col(KEYS).cast(pl.Int64), pl.col("target").cast(pl.Int8))
        .join(expected.select(KEYS).lazy(), on=KEYS, how="semi").sort(KEYS).collect()
    )
    if (
        not ref.select(*KEYS, "target", "tuning").equals(expected)
        or not ref["score"].is_finite().all()
    ):
        raise ValueError("Archived r02 candidate and label alignment failed")
    return ref["score"].to_numpy()


def assess(original, val, runs, output, sid_policy, build):
    meta, expected, per = official_suffix(val)
    per = per.with_columns(pl.Series("r02", metrics_for(per, expected, prior_ensemble(original, expected))))
    cached = (
        pl.read_parquet(sid_policy).with_columns(pl.col("feed_id").cast(pl.Int64))
        .join(per.select("feed_id"), on="feed_id", how="semi").sort("feed_id")
    )
    if not cached["feed_id"].equals(per["feed_id"]):
        raise ValueError("Known SID validation cache does not cover all official suffix feeds")
    np.testing.assert_allclose(cached["r02"], per["r02"], rtol=0, atol=1e-12)
    lengths = expected.group_by("feed_id").len().sort("feed_id")["len"].to_numpy()
    active = (lengths >= 51) & (lengths <= 119)
    incumbent = np.where(active, cached["deployment_behavioral"].to_numpy(), per["r02"].to_numpy())
    per = per.with_columns(pl.Series("sid_incumbent", incumbent), pl.Series("sid_active", active))

    files, model_frames = {}, {}
    feed, item = (expected[key].to_numpy() for key in KEYS)
    for seed in SEEDS:
        control, _, _ = make_plan(meta, "control", seed)
        large, _, _ = make_plan(meta, "expanded", seed)
        larger_first_pass = large[:EXPANDED]
        original_mask = meta["timestamp"].to_numpy() <= ARM_CUTOFFS["control"]
        if not np.array_equal(control[:CONTROL], larger_first_pass[original_mask[larger_first_pass]]):
            raise ValueError("Matched arms differ in the first-pass relative order of common feeds")
        pair = {}
        for arm in ARM_CUTOFFS:
            run, part = audit_run(runs / arm / f"seed-{seed}", meta, expected, arm, seed, build["anchors"][str(seed)])
            pair[arm] = run
            model_frames[arm, seed] = part
            value = ordinal(feed, item, part["score"].to_numpy())
            per = per.with_columns(pl.Series(f"{arm}_{seed}", metrics_for(per, expected, value)))
        for field in ("checkpoint_before_sha256", "actual_steps", "observed_feeds", "applied_dropout_seed_sha256"):
            if pair["control"][field] != pair["expanded"][field]:
                raise ValueError(f"Mismatched seed {seed} pair for {field}")
        files[str(seed)] = pair

    for arm in ARM_CUTOFFS:
        score = independent_ensemble([model_frames[arm, seed] for seed in SEEDS])
        values = metrics_for(per, expected, score)
        per = per.with_columns(
            pl.Series(f"ensemble_{arm}", values),
            pl.Series(f"preserve_sid_{arm}", np.where(active, incumbent, values)),
        )
    single = {
        str(seed): {
            "expanded_vs_control": record(per, f"control_{seed}", f"expanded_{seed}"),
            "expanded_vs_r02": record(per, "r02", f"expanded_{seed}"),
            "expanded_vs_current_sid": record(per, "sid_incumbent", f"expanded_{seed}"),
        } for seed in SEEDS
    }
    comparisons = {
        "expanded_vs_matched_control": ("ensemble_control", "ensemble_expanded"),
        "expanded_vs_r02": ("r02", "ensemble_expanded"),
        "control_vs_r02": ("r02", "ensemble_control"),
        "expanded_vs_current_sid": ("sid_incumbent", "ensemble_expanded"),
        "preserve_sid_expanded_vs_control": ("preserve_sid_control", "preserve_sid_expanded"),
        "preserve_sid_expanded_vs_current_sid": ("sid_incumbent", "preserve_sid_expanded"),
    }
    result = {
        "state": "completed", "fixed_suffix": {
            "feeds": SUFFIX, "candidates": len(expected), "sid_active_feeds": int(active.sum()),
            "suffix_label_sha256": label_hash(expected), "after_timestamp": EXPAND_END,
        },
        "per_seed": single, "equal_seed_ensembles": {name: record(per, a, b) for name, (a,b) in comparisons.items()},
        "ranker_outputs": {seed: {arm: r["validation_sha256"] for arm,r in arms.items()} for seed,arms in files.items()},
        "final_dropout_rng_state_sha256": {
            seed: {arm: r.get("final_dropout_rng_state_sha256") for arm, r in arms.items()}
            for seed, arms in files.items()
        },
        "rng": "Matched per-step seed values; padded shapes can yield different final RNG states",
        "same_relative_first_pass_order_on_common_feeds": True,
    }
    output.mkdir(parents=True, exist_ok=False)
    per.write_parquet(output / "per_feed.parquet", compression="zstd")
    write_json(output / "report.json", result)
    print(json.dumps({"suffix": result["fixed_suffix"], "per_seed": single,
                     "ensembles": result["equal_seed_ensembles"]}), flush=True)
