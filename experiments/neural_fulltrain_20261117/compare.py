"""Independently verify the completed full-train three-seed campaign."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluate import ranking_metrics

KEYS = ["feed_id", "item_id"]
SEEDS = [666, 42, 2026]


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def checked_scores(path, expected=None, labels=False):
    frame = pl.read_parquet(path)
    if len(frame) == 0 or frame.select(pl.struct(KEYS).n_unique()).item() != len(frame):
        raise ValueError(f"Empty or duplicate candidate keys: {path}")
    if not all(frame.schema[key].is_integer() for key in KEYS):
        raise ValueError(f"Noninteger keys: {path}")
    if not frame["score"].is_finite().fill_null(False).all():
        raise ValueError(f"Invalid scores: {path}")
    frame = frame.with_columns(pl.col(KEYS).cast(pl.Int64), pl.col("score").cast(pl.Float32)).sort(KEYS)
    columns = [*KEYS, *( ("target", "tuning") if labels else () )]
    if labels:
        frame = frame.with_columns(pl.col("target").cast(pl.Int8), pl.col("tuning").cast(pl.Boolean))
        if not frame["target"].is_in([0, 1]).all():
            raise ValueError(f"Invalid binary labels: {path}")
    if expected is not None and not frame.select(columns).equals(expected.select(columns)):
        raise ValueError(f"Candidate keys, labels, or split differ: {path}")
    return frame


def verify_official_labels(baseline, raw_root):
    official = (
        pl.scan_parquet(sorted((Path(raw_root) / "impressions").glob("*.parquet")))
        .filter(pl.col("timestamp") > 1790110848)
        .select("feed_id", "item_id", "target")
        .explode("item_id", "target")
        .with_columns(pl.col(KEYS).cast(pl.Int64), pl.col("target").cast(pl.Int8))
        .sort(KEYS).collect(engine="streaming")
    )
    if not baseline.select(*KEYS, "target").equals(official):
        raise ValueError("Baseline candidate keys or labels differ from official raw validation")


def ordinal(feed, item, score):
    """Independent NumPy reconstruction of descending score, ascending ID order."""
    order = np.lexsort((item, -np.asarray(score), feed))
    starts = np.r_[0, np.flatnonzero(np.diff(feed[order])) + 1]
    sizes = np.diff(np.r_[starts, len(feed)])
    position = np.arange(len(feed)) - np.repeat(starts, sizes)
    values = np.empty(len(feed), dtype=np.float32)
    values[order] = np.repeat(sizes, sizes) - position
    return values


def independent_ensemble(frames):
    feed, item = (frames[0][key].to_numpy() for key in KEYS)
    ranks = np.stack([ordinal(feed, item, frame["score"].to_numpy()) for frame in frames], axis=1)
    return ordinal(feed, item, ranks.astype(np.float64).mean(axis=1))


def per_feed_ndcg(feed, target, score):
    order = np.lexsort((target, -np.asarray(score, dtype=np.float32), feed))
    groups, labels = feed[order], target[order]
    starts = np.r_[0, np.flatnonzero(np.diff(groups)) + 1]
    sizes = np.diff(np.r_[starts, len(groups)])
    ranks = np.arange(len(groups)) - np.repeat(starts, sizes)
    discount = 1 / np.log2(np.arange(sizes.max()) + 2)
    positive_count = np.add.reduceat(labels, starts).astype(int)
    ideal = np.r_[0., discount.cumsum()][positive_count]
    dcg = np.add.reduceat(discount[ranks] * labels, starts)
    return groups[starts], np.divide(dcg, ideal, out=np.ones_like(dcg), where=ideal > 0)


def paired_bootstrap(delta, users, count=5000, seed=20261117):
    reverse = np.unique(users, return_inverse=True)[1]
    sizes, sums = np.bincount(reverse), np.bincount(reverse, weights=delta)
    rng = np.random.default_rng(seed)
    values = np.empty(count)
    for index in range(count):
        chosen = rng.integers(len(sizes), size=len(sizes))
        values[index] = sums[chosen].sum() / sizes[chosen].sum()
    return {"delta_ndcg": float(delta.mean()), "ci95": np.quantile(values, [.025, .975]).tolist(),
            "samples": count, "seed": seed, "user_clusters": len(sizes), "feeds": len(delta),
            "improved_feeds": int((delta > 0).sum()), "degraded_feeds": int((delta < 0).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, default=Path('/tmp/avito-fulltrain/results/train-r01'))
    parser.add_argument("--baseline", type=Path, default=Path('/tmp/avito-ml-cup-2026/history-neural-production-r01/validation_predictions.parquet'))
    parser.add_argument("--raw-val", type=Path, default=Path('/tmp/avito-model-plan/real_val'))
    parser.add_argument("--template", type=Path, default=Path('/tmp/avito-ml-cup-2026/neural-raw/test/sample_submission.parquet'))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    campaign_path = args.main / "campaign.json"
    campaign = json.loads(campaign_path.read_text())
    if campaign["state"] != "completed" or campaign["seeds"] != SEEDS:
        raise ValueError("Need the completed campaign with all three predetermined seeds")
    baseline = checked_scores(args.baseline, labels=True)
    if len(baseline) != 662210 or baseline["feed_id"].n_unique() != 6880:
        raise ValueError("Unexpected fixed comparison candidate coverage")
    verify_official_labels(baseline, args.raw_val)
    raw_metadata = pl.read_parquet(sorted((args.raw_val / "impressions").glob("*.parquet")),
                                   columns=["feed_id", "user_id", "timestamp"]).with_columns(pl.col("feed_id").cast(pl.Int64))
    metadata = baseline.select("feed_id", "tuning").unique().join(raw_metadata, on="feed_id", validate="1:1", how="left").sort("feed_id")
    if metadata["user_id"].null_count() or not metadata.select(
        ((pl.col("timestamp") > 1790110848) & (pl.col("tuning") == (pl.col("timestamp") <= 1790233728))).all()).item():
        raise ValueError("Chronological split or user metadata differ")
    metadata = metadata.with_columns(
        pl.when(pl.col("user_id") > 0).then(pl.col("user_id").cast(pl.Int64))
        .otherwise(-pl.col("feed_id") - 1).alias("user_cluster"))
    seed_frames, seed_reports, provenance = [], {}, []
    for seed in SEEDS:
        folder = args.main / f"seed-{seed}"
        run = json.loads((folder / "run.json").read_text())
        if run["state"] != "completed" or run["config"]["seed"] != seed or len(run["pretraining"]["parts"]) != 512:
            raise ValueError(f"Seed {seed} does not contain completed full-train pretraining")
        seed_frames.append(checked_scores(folder / "validation_predictions.parquet", baseline, labels=True))
        seed_reports[seed] = run
        provenance.extend({"path": str(path), "sha256": digest(path)} for path in
                          [folder / name for name in ("run.json", "pretrained.pt", "model.pt", "validation_predictions.parquet")])
    ensemble_path = args.main / "ensemble-validation.parquet"
    ensemble = checked_scores(ensemble_path, baseline, labels=True)
    if not np.array_equal(independent_ensemble(seed_frames), ensemble["score"].to_numpy()):
        raise ValueError("Kaggle validation ensemble differs from independent reconstruction")
    feed, target = (baseline[key].to_numpy() for key in ("feed_id", "target"))
    names = ["old_16shard_seed666", *[f"full_seed{seed}" for seed in SEEDS], "full_three_seed_ensemble"]
    frames = [baseline, *seed_frames, ensemble]
    per_feed = metadata
    metrics = {}
    for name, frame in zip(names, frames):
        ids, values = per_feed_ndcg(feed, target, frame["score"].to_numpy())
        if not np.array_equal(ids, metadata["feed_id"].to_numpy()):
            raise ValueError("Metric groups differ from user-cluster metadata")
        per_feed = per_feed.with_columns(pl.Series(name, values))
        metrics[name] = {}
        for label, flag, count in [("tuning", True, 2069), ("late", False, 4811)]:
            part = frame.filter(pl.col("tuning") == flag)
            measured = ranking_metrics(part["feed_id"], part["target"], part["score"])
            if measured["groups"] != count or abs(measured["ndcg"] - per_feed.filter(pl.col("tuning") == flag)[name].mean()) > 1e-12:
                raise ValueError("Independent per-feed calculation differs from official metric")
            metrics[name][label] = measured
    for seed in SEEDS:
        for label, run_key in [("tuning", "tuning"), ("late", "holdout")]:
            if abs(metrics[f"full_seed{seed}"][label]["ndcg"] - seed_reports[seed][run_key]["ndcg"]) > 1e-12:
                raise ValueError("Saved seed metrics do not match predictions")
    variability = {}
    comparisons = {}
    for label, flag in [("tuning", True), ("late", False)]:
        values = [metrics[f"full_seed{seed}"][label]["ndcg"] for seed in SEEDS]
        variability[label] = {"seeds": SEEDS, "values": values, "mean": float(np.mean(values)), "sample_std": float(np.std(values, ddof=1))}
        part = per_feed.filter(pl.col("tuning") == flag)
        comparisons[label] = {}
        for description, candidate in [("primary_full_ensemble_vs_old_single", "full_three_seed_ensemble"),
                                        ("secondary_same_seed666_vs_old_single", "full_seed666")]:
            comparisons[label][description] = paired_bootstrap((part[candidate] - part[names[0]]).to_numpy(), part["user_cluster"].to_numpy())
    if abs(variability["late"]["mean"] - campaign["late_mean"]) > 1e-12 or abs(variability["late"]["sample_std"] - campaign["late_std"]) > 1e-12:
        raise ValueError("Kaggle seed variability report differs from independent metrics")
    for label in ("tuning", "late"):
        if abs(metrics[names[-1]][label]["ndcg"] - campaign["ensemble"][label]["ndcg"]) > 1e-12:
            raise ValueError("Kaggle ensemble metrics differ from independent metrics")
    template = pl.read_parquet(args.template, columns=KEYS).with_columns(pl.col(KEYS).cast(pl.Int64)).sort(KEYS)
    test_path = args.main / "submission-ensemble.parquet"
    schema = pl.read_parquet_schema(test_path)
    if schema != {"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32}:
        raise ValueError("Ensemble submission schema differs from the required format")
    test = checked_scores(test_path, template)
    if len(test) != 2904806 or test["feed_id"].n_unique() != 28595:
        raise ValueError("Test coverage differs from the official template")
    if not test.group_by("feed_id").agg(pl.col("score").n_unique().alias("unique"), pl.len().alias("size")).select((pl.col("unique") == pl.col("size")).all()).item():
        raise ValueError("Ensemble test scores are not unique within every feed")
    test_seeds = [checked_scores(args.main / f"seed-{seed}/submission.parquet", template) for seed in SEEDS]
    if not np.array_equal(independent_ensemble(test_seeds), test["score"].to_numpy()):
        raise ValueError("Kaggle test ensemble differs from independent reconstruction")
    provenance.extend({"path": str(path), "sha256": digest(path)} for path in
                      [args.baseline, campaign_path, ensemble_path, test_path, *[args.main / f"seed-{seed}/submission.parquet" for seed in SEEDS]])
    selected = "full_three_seed_ensemble" if metrics[names[-1]]["tuning"]["ndcg"] > metrics[names[0]]["tuning"]["ndcg"] else names[0]
    report = {"state": "completed", "verified_at_utc": datetime.now(timezone.utc).isoformat(), "metrics": metrics,
              "official_raw_validation_labels_match": True,
              "seed_variability": variability, "paired_user_bootstrap": comparisons,
              "validation_ensemble_bit_exact_reconstruction": True, "test_ensemble_bit_exact_reconstruction": True,
              "test": {"rows": len(test), "feeds": test["feed_id"].n_unique(), "keys_match_template": True,
                       "finite_scores": True, "unique_scores_per_feed": True, "schema": {key: str(value) for key, value in schema.items()},
                       "sha256": digest(test_path)}, "choice_by_tuning_only": selected,
              "selection": "Equal weights for all three predetermined seeds; no best-seed selection. Candidate choice uses tuning only.",
              "limitations": ["Late split has been reused in earlier research and is not an untouched final holdout.",
                              "Primary comparison changes both training scale and seed ensembling; its gain cannot be attributed solely to more data.",
                              "Same-seed comparison also changes pretraining schedule, shuffling, OOF-prior treatment, hardware and numeric precision.",
                              "Three seeds provide limited information about training variability.",
                              "Bootstrap intervals are marginal descriptive uncertainty, not multiplicity-adjusted confirmatory tests.",
                              "Local validation changes do not establish a public leaderboard improvement."],
              "inputs": provenance, "source_sha256": digest(__file__), "metric_source_sha256": digest(ROOT / "evaluate.py")}
    args.output.mkdir(parents=True, exist_ok=False)
    per_feed.write_parquet(args.output / "per_feed.parquet", compression="zstd")
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"state": "completed", "seed_variability": variability,
                      "primary_comparison": {label: values["primary_full_ensemble_vs_old_single"] for label, values in comparisons.items()},
                      "choice_by_tuning_only": selected, "test_sha256": report["test"]["sha256"]}, indent=2))


if __name__ == "__main__":
    main()
