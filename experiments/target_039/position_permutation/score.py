"""Fit the archived position teacher recipe on early users and rank candidates of later feeds."""
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import polars as pl

from experiments.target_039.production_policy_distillation import measure as reference


HERE = Path(__file__).resolve().parent
SCORES = Path("/tmp/avito-position-permutation/scores")
VAL = Path("/tmp/avito-model-plan/real_val/impressions")
SOURCE_DAY = 20703  # Two complete UTC days after the partial initial day.
META = ["feed_id", "timestamp", "user_id", "feed_size"]
SPECS = dict(reference.COMMON, objective="regression", num_leaves=31, min_data_in_leaf=256,
             learning_rate=.07, lambda_l2=5., max_bin=63)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def stats(feeds):
    return {
        "feeds": len(feeds), "candidates": int(feeds["feed_size"].sum()),
        "known_users": feeds.filter(pl.col("user_id") > 0)["user_id"].n_unique(),
        "anonymous_feeds": int((feeds["user_id"] == 0).sum()),
        "min_timestamp": feeds["timestamp"].min(), "max_timestamp": feeds["timestamp"].max(),
    }


def partition(paths):
    archive = pl.scan_parquet(paths)
    raw = archive.select(META).unique().collect()
    if raw["feed_id"].n_unique() != len(raw) or archive.select(pl.len()).collect().item() != raw["feed_size"].sum():
        raise ValueError("Expected complete feeds with unambiguous metadata in the prepared archive")
    cutoff = (SOURCE_DAY + 1) * 86400
    earlier = raw.filter(pl.col("timestamp") < cutoff)
    later = raw.filter(pl.col("timestamp") >= cutoff)
    known_val = (pl.scan_parquet(str(VAL / "*.parquet")).select("user_id").unique()
                 .filter(pl.col("user_id") > 0).collect()["user_id"])
    # Exclude all known randomized-evaluation users so that the output can be used for subsequent training.
    later_without_val = later.filter(~pl.col("user_id").is_in(known_val.implode()))
    repeated_positions = (archive.filter(pl.col("timestamp") >= cutoff).group_by("feed_id")
                          .agg(pl.len().alias("n"), pl.col("pos").n_unique().alias("n_pos"))
                          .filter(pl.col("n") != pl.col("n_pos")).select("feed_id").collect()["feed_id"])
    later_eligible = later_without_val.filter(~pl.col("feed_id").is_in(repeated_positions.implode()))
    reserved = pl.concat([later["user_id"], known_val]).unique()
    reserved = reserved.filter(reserved > 0)
    source = earlier.filter(pl.col("feed_id") % 2 == 0)
    fit = source.filter(~pl.col("user_id").is_in(reserved.implode()))
    if fit["timestamp"].max() >= later_eligible["timestamp"].min():
        raise ValueError("Teacher fitting and score pool must have strictly ordered timestamps")
    if set(fit["user_id"]).intersection(later_eligible["user_id"]) - {0}:
        raise ValueError("Known teacher-fit user occurs in the score pool")
    if set(fit["feed_id"]).intersection(later_eligible["feed_id"]):
        raise ValueError("Feed occurs in both teacher-fit set and score pool")
    report = {
        "prepared": stats(raw), "early_period": stats(earlier), "early_even_ids": stats(source),
        "early_after_user_exclusions": stats(fit), "later_period": stats(later),
        "later_after_val_user_exclusions": stats(later_without_val), "later_with_unambiguous_positions": stats(later_eligible),
        "ambiguous_pos_excluded": sorted(set(later_without_val["feed_id"]) & set(repeated_positions)),
        "known_randomized_val_users_excluded": len(known_val),
        "held_known_fit_user_overlap": 0, "held_fit_feed_overlap": 0, "strict_time_cutoff_exclusive_fit": cutoff,
    }
    return fit, later_eligible, report


def aligned_rows(paths, ids, columns):
    return (pl.scan_parquet(paths).filter(pl.col("feed_id").is_in(ids.implode())).select(columns).collect())


def fit_teacher(paths, fit):
    labels = 1.0 - (pl.col("pos").rank().over("feed_id") - .5) / pl.len().over("feed_id")
    x = (aligned_rows(paths, fit["feed_id"], ["feed_id", "item_id", "pos", *reference.FEATURES])
         .sort("feed_id", "item_id", "pos").with_columns(labels.alias("label")))
    if len(x) != fit["feed_size"].sum() or x.select(pl.struct("feed_id", "pos").n_unique()).item() != len(x):
        raise ValueError("Incomplete fitting feeds or duplicate within-feed positions")
    model = lgb.train(SPECS, lgb.Dataset(x.select(reference.FEATURES).to_numpy(order="c"),
                      label=x["label"].to_numpy(), categorical_feature=[0]),
                      num_boost_round=reference.PRODUCTION_ROUNDS)
    path = HERE / "position_teacher.txt"
    model.save_model(str(path))
    return lgb.Booster(model_file=str(path)), path


def score_file(path, ids, model, output, threads=8):
    cols = [*META[:3], "pos", *reference.FEATURES]
    rows = aligned_rows(path, ids, cols).sort("feed_id", "pos")
    pos = rows.select(pl.struct("feed_id", "pos").n_unique()).item()
    if pos != len(rows):
        raise ValueError("Duplicate historical positions")
    score = pl.Series("teacher", model.predict(rows.select(reference.FEATURES).to_numpy(order="c"), num_threads=threads))
    if not score.is_finite().all():
        raise ValueError("Nonfinite score returned by the teacher")
    by_feed = (rows.select(META).with_columns(score).with_columns(
        (2 * pl.col("teacher").rank("average").over("feed_id")).cast(pl.UInt16).alias("rank2"))
        .group_by("feed_id", maintain_order=True)
        .agg(pl.col("timestamp", "user_id", "feed_size").first(), pl.col("rank2")))
    if not (by_feed["feed_size"] == by_feed["rank2"].list.len()).all():
        raise ValueError("Feature rows did not cover the complete feed")
    packed = by_feed.drop("feed_size")
    stage = output.with_suffix(".partial")
    packed.write_parquet(stage, compression="zstd")
    stage.replace(output)
    return dict(feeds=len(packed), rows=len(rows), input=path.name, output=output.name, sha256=digest(output))


def main():
    paths = sorted((reference.PREPARED / "train").glob("*.parquet"))
    if len(paths) != 64:
        raise ValueError("Expected the same 64 prepared train shards")
    SCORES.mkdir(parents=True, exist_ok=True)
    fit, eligible, roster = partition(paths)
    print(json.dumps(roster), flush=True)
    model, weights = fit_teacher(paths, fit)
    print("Teacher fitted", flush=True)
    parts = []
    for i, path in enumerate(paths):
        parts.append(score_file(path, eligible["feed_id"], model, SCORES / f"part-{i:03}.parquet"))
        if i % 8 == 0:
            print(f"Scored {i+1}/{len(paths)}", flush=True)
    check = pl.scan_parquet(str(SCORES / "part-*.parquet")).select("feed_id").collect()["feed_id"]
    if len(check) != len(eligible) or set(check) != set(eligible["feed_id"]):
        raise ValueError("Shard predictions differ from selected feeds")
    if sum(p["rows"] for p in parts) != eligible["feed_size"].sum():
        raise ValueError("Unexpected final candidate count")
    report = {
        "schema": "One row per feed. rank2 is twice the average tied ascending teacher-score rank, in original pos order. Higher means earlier. Gaps in pos are ignored.",
        "teacher_recipe": "Original LightGBM position teacher refitted on earlier independent users. Ranked position percentile is the sole target.",
        "params": SPECS, "rounds": reference.PRODUCTION_ROUNDS, "features": reference.FEATURES,
        "model_sha256": digest(weights), "metadata": roster, "files": parts,
    }
    (HERE / "scoring.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Verified all scores and saved scoring.json", flush=True)


if __name__ == "__main__":
    main()
