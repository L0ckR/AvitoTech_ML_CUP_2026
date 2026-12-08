"""Verify and compare the matched production-coverage pilot on official held feeds."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import (
    KEYS,
    checked_scores,
    digest,
    independent_ensemble,
    ordinal,
    paired_bootstrap,
    per_feed_ndcg,
    verify_official_labels,
)
from neural_train import FIT_END, TUNE_END

ARMS = ("wide", "repeat")
STAGES = ("P", "R")
SEEDS = (666, 42)
R02_SHA256 = "a6c4710d306f0e4798ce70d7bab35a5c55e2194bef5a8adc0e52578e839d95db"
SID_SHA256 = "eeae973dcdc50fa39819dd014849b4021fd5f52f6f5642fd79b90d62ed383108"


def load_reference(raw_val, r02, sid):
    baseline_path = r02 / "ensemble-validation.parquet"
    source_hashes = {"r02": digest(baseline_path), "sid": digest(sid)}
    if source_hashes != {"r02": R02_SHA256, "sid": SID_SHA256}:
        raise ValueError("Expected the original r02 ensemble and SID validation artifact")
    baseline = checked_scores(baseline_path, labels=True)
    if len(baseline) != 662_210 or baseline["feed_id"].n_unique() != 6_880:
        raise ValueError("Expected the complete chronological holdout")
    verify_official_labels(baseline, raw_val)
    meta = (
        pl.scan_parquet(sorted((raw_val / "impressions").glob("*.parquet")))
        .filter(pl.col("timestamp") > FIT_END)
        .select(pl.col("feed_id").cast(pl.Int64), "user_id", "timestamp")
        .sort("feed_id").collect()
        .with_columns((pl.col("timestamp") <= TUNE_END).alias("tuning"))
        .with_columns(
            pl.when(pl.col("user_id") > 0).then(pl.col("user_id").cast(pl.Int64))
            .otherwise(-pl.col("feed_id") - 1).alias("user_cluster")
        )
    )
    counts = baseline.group_by("feed_id").len(name="n_candidates").sort("feed_id")
    if not meta.select("feed_id").equals(counts.select("feed_id")) or meta["tuning"].sum() != 2_069:
        raise ValueError("Validation feed keys or time slices differ from the original holdout")
    meta = meta.with_columns(
        counts["n_candidates"], counts["n_candidates"].is_between(51, 119).alias("sid_active")
    )
    if not baseline.select("feed_id", "tuning").unique().sort("feed_id").equals(meta.select("feed_id", "tuning")):
        raise ValueError("Baseline tuning labels do not match the official chronology")
    if meta["sid_active"].sum() != 1_895:
        raise ValueError("Unexpected number of feeds in the incumbent SID gate")

    feed, item, target = (baseline[k].to_numpy() for k in (*KEYS, "target"))
    base_ranks = ordinal(feed, item, baseline["score"].to_numpy())
    _, base_ndcg = per_feed_ndcg(feed, target, base_ranks)
    sid_frame = pl.read_parquet(sid).sort("feed_id")
    meta_columns = ["feed_id", "user_id", "timestamp", "tuning", "user_cluster"]
    if not sid_frame.select(meta_columns).equals(meta.select(meta_columns)):
        raise ValueError("SID validation feed metadata do not match the official holdout")
    np.testing.assert_allclose(sid_frame["r02"], base_ndcg, atol=1e-12, rtol=0)
    incumbent = np.where(meta["sid_active"], sid_frame["deployment_behavioral"], base_ndcg)
    return baseline, meta, base_ranks, base_ndcg, incumbent, source_hashes


def load_prediction(path, expected):
    frame = checked_scores(path, expected)
    if "target" not in frame.columns or not frame["target"].is_in([0, 1]).fill_null(False).all():
        raise ValueError(f"Missing or nonbinary labels at {path}")
    targets = frame["target"].cast(pl.Int8).alias("target")
    if not targets.equals(expected["target"]):
        raise ValueError(f"Labels do not match the official validation archive at {path}")
    if "tuning" in frame.columns and not frame["tuning"].equals(expected["tuning"]):
        raise ValueError(f"Supplied split labels differ from the official chronology at {path}")
    return frame


def evaluate_outputs(output, raw_val, r02, sid, comparison=None, seeds=SEEDS):
    """Read complete prediction pairs and write an independently replayable held report."""
    output, raw_val, r02, sid = map(Path, (output, raw_val, r02, sid))
    comparison = Path(comparison) if comparison is not None else output / "comparison"
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or set(seeds) - set(SEEDS):
        raise ValueError("Need at least one distinct planned r02 seed")
    baseline, meta, base_ranks, base_ndcg, incumbent, source_hashes = load_reference(raw_val, r02, sid)
    feed, item, target = (baseline[k].to_numpy() for k in (*KEYS, "target"))
    active = meta["sid_active"].to_numpy()
    scores = {"r02": base_ndcg, "sid": incumbent}
    predictions, contrasts = {}, []
    reference_present = [
        (output / f"seed-{seed}" / "r_only/validation-R.parquet").is_file()
        for seed in seeds
    ]
    if any(reference_present) and not all(reference_present):
        raise ValueError("Randomized-only validation predictions must cover all evaluated seeds")
    use_randomized_only = all(reference_present)

    def arms_for(stage):
        return (*ARMS, "r_only") if stage == "R" and use_randomized_only else ARMS

    for seed in seeds:
        name = f"r02_seed_{seed}"
        source = r02 / f"seed-{seed}/validation_predictions.parquet"
        original = checked_scores(source, baseline, labels=True)
        source_hashes[name] = digest(source)
        scores[name] = per_feed_ndcg(feed, target, ordinal(feed, item, original["score"].to_numpy()))[1]
        for stage in STAGES:
            contrasts.append((f"wide_{stage}_{seed}", f"repeat_{stage}_{seed}"))
            for arm in arms_for(stage):
                key = f"{arm}_{stage}_{seed}"
                path = output / f"seed-{seed}" / arm / f"validation-{stage}.parquet"
                frame = load_prediction(path, baseline)
                predictions[key] = frame
                source_hashes[key] = digest(path)
                scores[key] = per_feed_ndcg(feed, target, ordinal(feed, item, frame["score"].to_numpy()))[1]
                contrasts.append((key, name))

    for stage in STAGES:
        for arm in arms_for(stage):
            name = f"{arm}_{stage}"
            ranks = independent_ensemble([predictions[f"{name}_{seed}"] for seed in seeds])
            scores[name] = per_feed_ndcg(feed, target, ranks)[1]
            blended = per_feed_ndcg(feed, target, ordinal(feed, item, 3 * base_ranks + ranks))[1]
            mixed = f"preserve_sid_{name}"
            scores[mixed] = np.where(active, incumbent, blended)
            contrasts.extend(((name, "r02"), (mixed, "sid")))
        contrasts.extend(
            ((f"wide_{stage}", f"repeat_{stage}"),
             (f"preserve_sid_wide_{stage}", f"preserve_sid_repeat_{stage}"))
        )
    if use_randomized_only:
        contrasts.extend((("wide_R", "r_only_R"), ("preserve_sid_wide_R", "preserve_sid_r_only_R")))

    validation = {}
    early = meta["tuning"].to_numpy()
    clusters = meta["user_cluster"].to_numpy()
    for name, selected in (("early", early), ("late", ~early)):
        validation[name] = {
            "feeds": int(selected.sum()),
            "sid_active_feeds": int((selected & active).sum()),
            "ndcg": {key: float(value[selected].mean()) for key, value in scores.items()},
            "comparisons": {
                f"{a}_vs_{b}": paired_bootstrap((scores[a] - scores[b])[selected], clusters[selected])
                for a, b in contrasts
            },
        }
    comparison.mkdir(parents=True, exist_ok=True)
    temporary = comparison / "per_feed.parquet.partial"
    per_feed = comparison / "per_feed.parquet"
    meta.with_columns([pl.Series(key, value) for key, value in scores.items()]).write_parquet(temporary)
    temporary.replace(per_feed)
    report = {
        "state": "completed",
        "seeds": list(seeds),
        "validation_rows": len(baseline),
        "fit_end": FIT_END,
        "tune_end": TUNE_END,
        "r02_rank_weight": 0.75,
        "sid_active_candidate_range": [51, 119],
        "source_sha256": source_hashes,
        "per_feed_sha256": digest(per_feed),
        "validation": validation,
        "limitations": [
            "Both chronological windows have been used in earlier experiments.",
            "Bootstrap intervals are paired across users on the held feeds and do not average over training runs.",
            "Comparison to r02 uses its released adaptive checkpoints and three-seed ensemble.",
        ],
    }
    temporary = comparison / "report.json.partial"
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(comparison / "report.json")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True, help="Root of downloaded seed/arm predictions")
    cli.add_argument("--raw-val", type=Path, required=True)
    cli.add_argument("--r02", type=Path, required=True)
    cli.add_argument("--sid", type=Path, required=True)
    cli.add_argument("--comparison", type=Path, help="Separate output directory for independent replay")
    cli.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = cli.parse_args()
    result = evaluate_outputs(args.output, args.raw_val, args.r02, args.sid, args.comparison, args.seeds)
    print(json.dumps({key: {
        name: wave["comparisons"][name] for name in ("wide_P_vs_repeat_P", "wide_R_vs_repeat_R",
                                                   "preserve_sid_wide_R_vs_sid")
    } for key, wave in result["validation"].items()}, indent=2))
