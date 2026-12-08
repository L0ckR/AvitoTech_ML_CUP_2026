"""Score new long feeds with the archived teacher and freeze selections before joining targets."""

from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import lightgbm as lgb
import numpy as np
import polars as pl

from features import candidate_features
from experiments.target_039.position_permutation import score, measure
from .roster_stage import HERE, OLD, WORK, members

EMBED = Path("/tmp/avito-ml-cup-2026/neural-raw/train/item_embeddings")
RAW = WORK / "raw-inventory.json"
FEATURES = WORK / "features"
SCORES = WORK / "scores"
METRICS = WORK / "metrics"
SOURCE = HERE.parent
LENGTH = 120
MODEL = SOURCE / "position_teacher.txt"
IDS = ["feed_id", "timestamp", "user_id", "size"]
METRIC_COLUMNS = [*IDS, "central80", "observed_pit", "rho", "random_central80", "mix25_central80"]


def read_mmap():
    params = json.loads((EMBED / "data.meta").read_text())
    params["shape"] = tuple(params["shape"])
    return np.memmap(EMBED / "data.memmap", mode="r", **params)


def exclusions():
    paths = sorted((score.reference.PREPARED / "train").glob("*.parquet"))
    fit, _, coverage = score.partition(paths)
    previous = json.loads((SOURCE / "scoring.json").read_text())
    if coverage != previous["metadata"] or score.digest(MODEL) != previous["model_sha256"]:
        raise ValueError("Teacher fit population or weights changed")
    fit.write_parquet(WORK / "teacher-fit.parquet")
    val = (
        pl.scan_parquet(str(score.VAL / "*.parquet")).select("feed_id", "timestamp", "user_id").collect()
    )
    val.write_parquet(WORK / "val.parquet")
    return coverage


def eligible(raw, low, high):
    fit = pl.read_parquet(WORK / "teacher-fit.parquet")
    val = pl.read_parquet(WORK / "val.parquet")
    fit_u = fit["user_id"].filter(fit["user_id"] > 0).unique()
    val_u = val["user_id"].filter(val["user_id"] > 0).unique()
    stats = {}
    scan = pl.scan_parquet(raw)
    m = (
        scan.select(
            "feed_id",
            "timestamp",
            "user_id",
            pl.col("item_id").list.len().alias("size"),
            pl.col("pos").list.n_unique().alias("pos_unique"),
        )
        .filter((pl.col("size") >= LENGTH) & pl.col("timestamp").is_between(low, high))
        .collect()
    )
    stats["long_in_period"] = len(m)
    for summary, column, forbidden in (
        ("teacher_feeds", "feed_id", fit["feed_id"]),
        ("validation_feeds", "feed_id", val["feed_id"]),
        ("validation_users", "user_id", val_u),
        ("teacher_users", "user_id", fit_u),
    ):
        bad = m[column].is_in(forbidden.implode())
        stats[summary] = bad.sum()
        m = m.filter(~bad)
    ambiguous = m["pos_unique"] != m["size"]
    stats["ambiguous_positions"] = ambiguous.sum()
    m = m.filter(~ambiguous).drop("pos_unique")
    if (
        m["feed_id"].n_unique() != len(m)
        or low <= fit["timestamp"].max()
        or high >= val["timestamp"].min()
    ):
        raise ValueError("Training overlap or duplicate feed")
    return m, stats


def make_features(raw, roster, dest):
    ids = roster["feed_id"].implode()
    with TemporaryDirectory(dir=WORK) as tmp:
        source = Path(tmp) / "eligible.parquet"
        pl.scan_parquet(raw).filter(pl.col("feed_id").is_in(ids)).drop("target").collect().write_parquet(
            source
        )
        result = candidate_features(source, read_mmap())
        if len(result) != roster["size"].sum() or "target" in result.columns:
            raise ValueError("Feature generation changed row coverage or accessed labels")
        temp = dest.with_suffix(".partial")
        result.write_parquet(temp, compression="zstd")
        temp.replace(dest)


def process_shard(task):
    index, raw, low, high, replay = task
    raw = Path(raw)
    dest = (WORK / "replay" if replay else FEATURES) / raw.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    roster, exclusions = eligible(raw, low, high)
    make_features(raw, roster, dest)
    name = f"part-{index:03d}.parquet"
    score_path = SCORES / name
    summary = score.score_file(
        dest, roster["feed_id"], lgb.Booster(model_file=str(MODEL)), score_path, threads=2
    )
    measure.measure_part(score_path, METRICS)
    measurements = pl.read_parquet(METRICS / name)
    if replay:
        archived = (
            pl.read_parquet(score.SCORES / name)
            .filter(pl.col("feed_id").is_in(roster["feed_id"].implode()))
            .sort("feed_id")
        )
        current = pl.read_parquet(score_path).sort("feed_id")
        # Verify ranks even if a different CPU library perturbs near-tied input floating features.
        if not current.equals(archived):
            diff = current.join(archived, on="feed_id", suffix="_old").filter(
                pl.col("rank2") != pl.col("rank2_old")
            )
            raise ValueError(
                f"Position teacher does not reproduce {len(diff)} of {len(current)} archived feeds"
            )
        frozen = pl.read_parquet(SOURCE / "per_feed.parquet").filter(
            pl.col("feed_id").is_in(roster["feed_id"].implode())
        )
        if (
            not frozen.sort("feed_id")
            .select(METRIC_COLUMNS)
            .equals(measurements.sort("feed_id").select(METRIC_COLUMNS))
        ):
            raise ValueError("The original conditional permutation classifications did not reproduce")
    record = {
        **summary,
        "raw_shard": raw.name,
        "permutation_stream": index,
        "excluded": exclusions,
        "features_sha256": score.digest(dest),
        "measurements_sha256": score.digest(METRICS / name),
    }
    return record


def assemble(raw, parts, replay, coverage):
    old = (
        pl.read_parquet(SOURCE / "per_feed.parquet")
        .filter(pl.col("size") >= LENGTH)
        .select(METRIC_COLUMNS)
    )
    if len(old) != 74503 or old["central80"].sum() != 19223:
        raise ValueError("Archive did not contain the expected original long cohort")
    tables = [old.with_columns(pl.lit(False).alias("added_shard"))]
    for part in parts:
        m = pl.read_parquet(METRICS / part["output"]).select(METRIC_COLUMNS)
        tables.append(m.with_columns(pl.lit(True).alias("added_shard")))
    pools = pl.concat(tables).sort("feed_id")
    source = pl.concat(
        [
            pl.scan_parquet(path).select(
                "feed_id", pl.lit(int(name.split("-")[1])).cast(pl.Int32).alias("shard")
            )
            for name, path in raw.items()
        ]
    ).collect()
    if source["feed_id"].n_unique() != len(source) or pools["feed_id"].n_unique() != len(pools):
        raise ValueError("Training source shards overlap")
    pools = pools.join(source, on="feed_id", validate="1:1", how="left")
    if pools.null_count().to_numpy().any():
        raise ValueError("Roster not covered")
    pools.write_parquet(HERE / "roster-unlabeled.parquet", compression="zstd")
    # The registered central80 decision is now frozen. Look up counts for matching only.
    frozen = pl.read_parquet(HERE / "roster-unlabeled.parquet")
    targets = pl.concat(
        [
            pl.scan_parquet(path).select(
                "feed_id",
                pl.col("target").list.sum().cast(pl.Int64).alias("positives"),
                pl.col("item_id").list.len().alias("raw_size"),
            )
            for path in raw.values()
        ]
    ).collect()
    labeled = frozen.join(targets, on="feed_id", how="left", validate="1:1")
    if (
        not (labeled["raw_size"] == labeled["size"]).all()
        or not labeled["positives"].is_between(1, labeled["size"]).all()
    ):
        raise ValueError("Invalid label counts or candidate coverage")
    labeled.drop("raw_size").write_parquet(HERE / "roster.parquet", compression="zstd")
    features = {
        name: str((score.reference.PREPARED / "train" if name in OLD else FEATURES) / name)
        for name in raw
    }
    (WORK / "feature-inventory.json").write_text(json.dumps(features, indent=2) + "\n")
    report = {
        "raw_count": len(raw),
        "original_count": len(OLD),
        "new_count": len(parts),
        "shards": "Seed 666 permutation of all 512 official train members, first 128.",
        "teacher_training_known_users": coverage["early_after_user_exclusions"]["known_users"],
        "teacher_sha256": score.digest(MODEL),
        "teacher_fit": coverage["early_after_user_exclusions"],
        "old_shard_replay": replay,
        "new_shards": parts,
        "additional_exclusions": {k: sum(p["excluded"][k] for p in parts) for k in parts[0]["excluded"]},
        "cohorts": labeled.group_by("added_shard")
        .agg(
            pl.len().alias("eligible"),
            pl.col("central80").sum().alias("selected"),
            pl.col("size").sum().alias("candidates"),
            pl.col("size").filter(pl.col("central80")).sum().alias("selected_candidates"),
            pl.col("positives").filter(pl.col("central80")).sum().alias("selected_positives"),
            pl.col("random_central80").mean(),
            (1 - pl.col("mix25_central80").mean()).alias("power25"),
        )
        .sort("added_shard")
        .to_dicts(),
        "unlabeled_sha256": score.digest(HERE / "roster-unlabeled.parquet"),
        "roster_sha256": score.digest(HERE / "roster.parquet"),
    }
    (HERE / "roster.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Completed", report["cohorts"], flush=True)


def main():
    for d in (SCORES, METRICS, FEATURES):
        d.mkdir(exist_ok=True, parents=True)
    coverage = exclusions()
    low = coverage["strict_time_cutoff_exclusive_fit"]
    high = coverage["later_with_unambiguous_positions"]["max_timestamp"]
    original = sorted(OLD)[0]
    replay = process_shard((0, OLD[original], low, high, True))
    print("Passed original teacher and permutation replay", replay["feeds"], flush=True)
    raw = json.loads(RAW.read_text())
    expected = {Path(i.filename).name for i in members(128)}
    if set(raw) != expected:
        raise ValueError("Raw input differs from frozen seeded expansion")
    additional = sorted(set(raw) - set(OLD))
    tasks = [(i, raw[name], low, high, False) for i, name in enumerate(additional, len(OLD))]
    with ProcessPoolExecutor(max_workers=5, mp_context=get_context("spawn")) as pool:
        parts = []
        for part in pool.map(process_shard, tasks):
            parts.append(part)
            if len(parts) % 8 == 0:
                print(f"Scored {len(parts)} of {len(tasks)} additional shards", flush=True)
    assemble(raw, parts, replay, coverage)


if __name__ == "__main__":
    main()
