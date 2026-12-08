"""Replay the matched production breadth audit without fitting a model."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import (
    digest, ordinal, per_feed_ndcg, verify_official_labels,
)

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = Path(__file__).with_name("overlap-protocol.json")
INVENTORY = Path("/tmp/avito-hindsight-expanded-039/inventory.json")
VAL = Path("/tmp/avito-model-plan/real_val")
R02 = ROOT / "solution/history-neural-fulltrain-r02/ensemble-validation.parquet"
FIT_END, TUNE_END = 1790110848, 1790233728
SEED = 666
BLOCK = 4
STRATA = ["day", "width", "history_bin", "positives"]


def matched_sample(paths, held):
    source = pl.scan_parquet(paths).select(
        "feed_id", "user_id", "timestamp",
        ((pl.col("timestamp") + 10_800) // 86_400).alias("day"),
        pl.col("item_id").list.len().alias("width"),
        pl.col("history__item_id").list.len().cast(pl.Int64).alias("history"),
        pl.col("target").list.sum().alias("positives"),
    ).collect()
    if source["feed_id"].n_unique() != len(source) or source["timestamp"].max() >= held["timestamp"].min():
        raise ValueError("Production feeds must be unique and predate the randomized holdout")
    exclude = held.filter(pl.col("user_id") > 0)["user_id"].unique().implode()
    eligible = source.filter(~pl.col("user_id").is_in(exclude))
    sample = (
        eligible.with_columns(
            seed_order=pl.col("feed_id").hash(seed=SEED), history_bin=pl.col("history") // 32,
        ).sort("seed_order", "feed_id")
        .with_columns(index=pl.int_range(pl.len()).over(STRATA), stratum_size=pl.len().over(STRATA))
        .filter(pl.col("index") < pl.col("stratum_size") // BLOCK * BLOCK)
        .with_columns(draw=(pl.col("index") % BLOCK).cast(pl.Int8))
    )
    stratum_sizes = sample.group_by([*STRATA, "draw"]).len()
    match = stratum_sizes.group_by(STRATA).agg(pl.len().alias("draws"), pl.col("len").n_unique().alias("sizes"))
    if not match.select(((pl.col("draws") == BLOCK) & (pl.col("sizes") == 1)).all()).item():
        raise ValueError("Production draws must have the same size in every stratum")
    sample_hash = hashlib.sha256(sample.select("feed_id", "draw").sort("feed_id").to_numpy().tobytes()).hexdigest()
    return sample, {
        "source_feeds": len(source), "eligible_feeds": len(eligible),
        "earliest_timestamp": source["timestamp"].min(), "latest_timestamp": source["timestamp"].max(),
        "matched_strata": len(match), "matched_membership_sha256": sample_hash,
    }


def production_support(paths, sample, held_item):
    target_items = pl.Series(np.unique(held_item)).cast(pl.Int32).implode()
    example = sample.select("feed_id", "draw").lazy()
    by_part = []
    for path in paths:
        counts = (
            pl.scan_parquet(path).select("feed_id", "item_id", "target", "category_id")
            .join(example, on="feed_id", how="inner").select("draw", "item_id", "target", "category_id")
            .explode("item_id", "target", "category_id")
            .with_columns(pl.when(pl.col("item_id").is_in(target_items)).then(pl.col("item_id")).alias("item_id"))
            .group_by("draw", "item_id", "category_id")
            .agg(pl.len().alias("rows"), pl.col("target").sum().alias("positives")).collect()
        )
        by_part.append(counts)
    support = pl.concat(by_part).group_by("draw", "item_id", "category_id").agg(pl.col("rows", "positives").sum())
    if (support["rows"].sum(), support["positives"].sum()) != (sample["width"].sum(), sample["positives"].sum()):
        raise ValueError("Candidate and positive counts disagree across source passes")
    return support


def exposure_counts(sample):
    budgets = sample.group_by("draw").agg(
        pl.len().alias("unique_feeds"), pl.col("width").sum().alias("candidate_rows"),
        pl.col("positives").sum().alias("positive_rows"),
        pl.col("user_id").filter(pl.col("user_id") > 0).n_unique().alias("known_users"),
        ((pl.col("history") + pl.col("width") + 1) ** 2).sum().alias("attention_cells"),
    ).sort("draw")
    if any(budgets[col].n_unique() != 1 for col in ("unique_feeds", "candidate_rows", "positive_rows")):
        raise ValueError("The matched candidate, feed or positive-visit budget changed")
    wide = {col: int(budgets[col].sum()) for col in ("unique_feeds", "candidate_rows", "positive_rows", "attention_cells")}
    wide["known_users"] = sample.filter(pl.col("user_id") > 0)["user_id"].n_unique()
    draws = []
    for arm in budgets.to_dicts():
        for col in ("candidate_rows", "positive_rows", "attention_cells"):
            arm[col] *= BLOCK
        arm["feed_exposures"] = BLOCK * arm["unique_feeds"]
        arm["relative_attention_cells_difference"] = arm["attention_cells"] / wide["attention_cells"] - 1
        draws.append(arm)
    wide["feed_exposures"] = wide["unique_feeds"]
    return wide, draws


def evaluate(support, arms, baseline, held):
    key_names = ("feed_id", "item_id", "target", "score")
    feeds, items, labels, scores = (baseline[col].to_numpy() for col in key_names)
    ids, starts, widths = np.unique(feeds, return_index=True, return_counts=True)
    if not np.array_equal(ids, held["feed_id"].to_numpy()) or not np.array_equal(scores, ordinal(feeds, items, scores)):
        raise ValueError("The incumbent must contain the exact held feeds and unique archive ranks")
    late = held["timestamp"].to_numpy() > TUNE_END
    row_late = np.repeat(late, widths)
    incumbent = per_feed_ndcg(feeds, labels, scores)[1]
    whole_category = support.group_by("category_id").agg(pl.col("rows").sum().alias("wide_rows"))

    def seen(stats, col):
        by_item = stats.group_by("item_id").agg(pl.col(col).sum())
        return baseline.select("item_id").join(by_item, on="item_id", how="left", maintain_order="left")[col].fill_null(0).to_numpy() > 0

    for col, kind in (("rows", "impressions"), ("positives", "actions")):
        broad = seen(support, col)
        for arm in arms:
            narrow = support.filter(pl.col("draw") == arm["draw"])
            if col == "rows":
                categories = narrow.group_by("category_id").agg(pl.col("rows").sum())
                margin = whole_category.join(categories, on="category_id", how="left").fill_null(0)
                disparity = (margin["wide_rows"].cast(pl.Int64) - BLOCK * margin["rows"].cast(pl.Int64)).abs().sum()
                arm["candidate_category_total_variation"] = disparity / (2 * margin["wide_rows"].sum())
            control = seen(narrow, col)
            if np.any(control & ~broad):
                raise ValueError("Every narrow observation must belong to wide")
            changed = broad & ~control
            oracle = scores.copy()
            for start, width in zip(starts, widths, strict=True):
                rows = np.flatnonzero(changed[start:start + width]) + start
                priority = np.lexsort((items[rows], -labels[rows]))
                oracle[rows[priority]] = np.sort(scores[rows])[::-1]
            delta = per_feed_ndcg(feeds, labels, oracle)[1] - incumbent
            if np.any(delta < -1e-12):
                raise ValueError("The rank-preserving oracle reduced NDCG")
            arm[kind] = {
                "wide_late_candidate_rows_with_support": int((broad & row_late).sum()),
                "narrow_late_candidate_rows_with_support": int((control & row_late).sum()),
                "wide_late_positive_rows_with_support": int((broad & row_late & (labels > 0)).sum()),
                "narrow_late_positive_rows_with_support": int((control & row_late & (labels > 0)).sum()),
                "only_newly_supported_slots_early_oracle_delta_ndcg": float(delta[~late].mean()),
                "only_newly_supported_slots_late_oracle_delta_ndcg": float(delta[late].mean()),
            }
    return {
        "candidate_rows_verified": len(baseline), "late_candidate_rows": int(row_late.sum()),
        "late_positive_rows": int(labels[row_late].sum()),
        "early_feeds": int((~late).sum()), "late_feeds": int(late.sum()),
    }


def run():
    inventory = json.loads(INVENTORY.read_text())
    if len(inventory) != 62:
        raise ValueError("The historical audit requires the 62 verified local production shards")
    paths = [record["path"] for _, record in sorted(inventory.items())]
    baseline = pl.read_parquet(R02).sort("feed_id", "item_id")
    verify_official_labels(baseline, VAL)
    held = (
        pl.scan_parquet(sorted((VAL / "impressions").glob("*.parquet")))
        .select("feed_id", "user_id", "timestamp").filter(pl.col("timestamp") > FIT_END).sort("feed_id").collect()
    )
    sample, source = matched_sample(paths, held)
    support = production_support(paths, sample, baseline["item_id"].to_numpy())
    wide, draws = exposure_counts(sample)
    holdout = evaluate(support, draws, baseline, held)
    return {
        "protocol_sha256": digest(PROTOCOL), "seed": SEED, "production_shards": len(paths),
        "inventory_sha256": digest(INVENTORY), "r02_validation_sha256": digest(R02),
        "production_source": source, "wide": wide, "narrow_repeated_draws": draws, "holdout": holdout,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n")
