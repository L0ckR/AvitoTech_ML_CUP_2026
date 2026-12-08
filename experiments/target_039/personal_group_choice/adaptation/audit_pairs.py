"""Rebuild fit pair labels from the original randomized impression lists."""
import json
from pathlib import Path

import polars as pl

from experiments.target_039.group_error_budget.duel_fit_transfer import NODES, randomized_pairs
from experiments.target_039.intent_switch.train import CANDIDATES, OOF
from experiments.target_039.personal_group_choice.features import GROUPS, VAL, WORK


HERE = Path(__file__).resolve().parent
KEY = ["feed_id", "group_a", "group_b"]


def audit():
    roster = pl.read_parquet(CANDIDATES, columns=["feed_id", "wave", "timestamp", "user_id"]).unique()
    fit = roster.filter(pl.col("wave") == 0)
    held = roster.filter(pl.col("wave") > 0)
    assert fit["feed_id"].n_unique() == fit.height == 7533
    known_overlap = set(fit.filter(pl.col("user_id") > 0)["user_id"]) & set(held["user_id"])
    assert not known_overlap and fit["timestamp"].max() < held["timestamp"].min()
    folds = pl.read_parquet(OOF / "folds.parquet").filter(pl.col("feed_id").is_in(fit["feed_id"].cast(pl.Int32).implode()))
    assert folds.height == fit.height and set(fit["feed_id"]) == set(folds["feed_id"])
    assert folds.group_by("user_group").agg(pl.col("fold").n_unique())["fold"].max() == 1

    raw = (pl.scan_parquet(str(VAL / "impressions/*.parquet"))
           .filter(pl.col("feed_id").is_in(fit["feed_id"].cast(pl.Int32).implode()))
           .select("feed_id", "item_id", "target").explode("item_id", "target")
           .with_columns(pl.col("feed_id", "item_id").cast(pl.Int64)).collect())
    keys = pl.read_parquet(GROUPS).filter(pl.col("wave") == 0)
    assert raw.height == keys.height == 726714
    mapped = raw.join(keys, on=["feed_id", "item_id"], how="left", validate="1:1")
    assert not mapped["group_key"].has_nulls()
    groups = mapped.group_by("feed_id", "group_key").agg(
        pl.col("rank").min().alias("first"),
        pl.col("item_id").sort_by("rank").first().alias("head"),
        pl.col("target").sort_by("rank").first().alias("head_target"),
        pl.col("target").sum().alias("group_targets"))
    groups = groups.sort("feed_id", "first").group_by("feed_id", maintain_order=True).head(5)
    groups = groups.filter(pl.col("group_key").is_between(0, NODES - 1))
    clicked = groups.filter(pl.col("head_target") == 1).select(
        "feed_id", pl.col("group_key").alias("winner"), pl.col("head").alias("winner_item"))
    skipped = groups.filter(pl.col("group_targets") == 0).select(
        "feed_id", pl.col("group_key").alias("loser"), pl.col("head").alias("loser_item"))
    expected = clicked.join(skipped, on="feed_id").with_columns(
        pl.min_horizontal("winner", "loser").alias("group_a"), pl.max_horizontal("winner", "loser").alias("group_b"),
        (pl.col("winner") < pl.col("loser")).cast(pl.Int64).alias("target_a"))
    features = pl.read_parquet(WORK / "randomized.parquet", columns=KEY + ["item_a", "item_b", "wave"])
    aligned = expected.join(features.filter(pl.col("wave") == 0), on=KEY, validate="1:1")
    assert aligned.height == expected.height
    for first, second, column in (("winner_item", "loser_item", "item_a"), ("loser_item", "winner_item", "item_b")):
        assert aligned.select((pl.when(pl.col("target_a") == 1).then(first).otherwise(second) == pl.col(column)).all()).item()

    feed, _, _, _, a, b, *_, y = randomized_pairs()
    training = pl.DataFrame({"feed_id": feed, "group_a": a, "group_b": b, "target_a": y})
    cols = KEY + ["target_a"]
    assert expected.select(pl.col(*cols).cast(pl.Int64)).sort(KEY).equals(training.select(cols).sort(KEY))
    return {"verified_raw_fit_candidates": raw.height, "fit_feeds": fit.height, "labeled_feeds": expected["feed_id"].n_unique(),
            "verified_duels": training.height, "known_fit_eval_user_overlap": len(known_overlap),
            "fit_folds_per_user_cluster": 1, "latest_fit_timestamp": fit["timestamp"].max(),
            "first_eval_timestamp": held["timestamp"].min()}


if __name__ == "__main__":
    result = audit()
    (HERE / "pair_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
