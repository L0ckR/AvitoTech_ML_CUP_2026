"""Make blinded affected-candidate rows for a frozen production-ranker insertion."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.learner.fit import FIT_END, OOF, TUNE_END
from experiments.target_039.old_interest_tenth.features import CANDIDATES

WORK = Path("/tmp/avito-old-interest-insertion-gate")
CHOICES = HERE.parent / "choices.parquet"
SOURCE_MANIFEST = HERE.parents[1] / "old_interest_duel/inputs.json"
FEATURES = [
    "rank", "feed_size", "category_id", "is_challenger", "challenger_rank", "challenger_count",
    *[f"{m}_{kind}" for m in ("nn_666", "nn_42", "nn_2026", "catboost", "lightgbm", "production")
      for kind in ("rank", "robust")],
    *[f"f{i}" for i in range(1, 6)], *[f"f{i}_feed_rank" for i in range(1, 6)],
    "embedding_cosine", "embedding_cosine_feed_rank", "history_category_id_count",
    "history_category_id_recency", "feed_category_count", "item_log_views", "item_engagement",
    "item_log_history_users", "history_32_max", "history_256_max", "same_category_32_max",
    "same_category_256_max", "slate_same_category_max", "slate_same_category_mean", "slate_cos_support_85",
    "history_vector_count", "raw_old_only", "recent_max", "old_max", "recent_n85", "old_n85",
    "old_n80", "history_length", "old_valid", "true_episodes85", "true_episodes80", "true_span85",
    "true_last85", "true_gap85", "true_latest_bout85",
]


def materialize(output):
    source = json.loads(SOURCE_MANIFEST.read_text())
    hashes = {"candidates": digest(CANDIDATES), "folds": digest(OOF / "folds.parquet"),
              "choices": digest(CHOICES)}
    if (hashes["candidates"] != source["candidates_sha256"]
            or hashes["folds"] != source["sources"]["oof_folds"]
            or hashes["choices"] != json.loads((HERE.parent / "training.json").read_text())["choices_sha256"]):
        raise ValueError("Unexpected source table, OOF folds or archive of production choices")
    frame = pl.read_parquet(CANDIDATES).select(pl.exclude("^control_.*$"))
    old = pl.col("wave") == 0
    if (not frame.filter(old)["target"].is_in([0, 1]).all() or
            not (frame.filter(~old)["target"] == -1).all()):
        raise ValueError("Incorrect training labels or unblinded later impressions")
    feeds = frame.group_by("feed_id").agg(
        pl.col("wave", "timestamp", "user_id", "feed_size").first(),
        pl.col("target").sum().alias("total_targets"),
        pl.len().alias("rows"), pl.col("rank").n_unique().alias("ranks"),
        pl.col("rank").min().alias("min_rank"), pl.col("rank").max().alias("max_rank"),
    ).sort("feed_id")
    if feeds.filter((pl.col("rows") != pl.col("feed_size")) | (pl.col("rows") != pl.col("ranks"))
                    | (pl.col("min_rank") != 1) | (pl.col("max_rank") != pl.col("rows"))).height:
        raise ValueError("Need every original feed position before computing the ideal DCG")
    wave = feeds["wave"].to_numpy()
    times = feeds["timestamp"].to_numpy()
    users = feeds["user_id"].to_numpy()
    if not (np.array_equal(wave, np.select([times <= FIT_END, times <= TUNE_END], [0, 1], default=2))
            and np.all(np.bincount(wave) == [7533, 2069, 4811])
            and not np.intersect1d(users[(wave == 0) & (users > 0)], users[(wave > 0) & (users > 0)]).size):
        raise ValueError("Unexpected time split or shared known user across fit and held")
    size = int(feeds["rows"].max())
    discount = np.r_[0., 1 / np.log2(np.arange(1, size+1) + 1)]
    count = feeds["total_targets"].to_numpy()
    if (count[wave == 0] < 1).any():
        raise ValueError("Training release expects one or more marked candidates per original feed")
    inv_ideal = np.full(len(feeds), -1.)
    inv_ideal[wave == 0] = 1 / np.cumsum(discount)[count[wave == 0]]
    folds = pl.read_parquet(OOF / "folds.parquet", columns=["feed_id", "fold", "user_group"])
    if folds.group_by("user_group").agg(pl.col("fold").n_unique())["fold"].max() != 1:
        raise ValueError("Original OOF split does not preserve known users")
    feeds = (feeds.with_columns(pl.Series("inv_ideal", inv_ideal))
             .join(folds.select(pl.col("feed_id").cast(pl.Int64), "fold"), on="feed_id",
                   how="left", validate="1:1").with_columns(pl.col("fold").fill_null(-1).cast(pl.Int8)))
    if not (feeds.filter(old)["fold"].is_in([0, 1, 2]).all() and (feeds.filter(~old)["fold"] == -1).all()):
        raise ValueError("Fold assignments disagree with the original training roster")

    # Reconstruct using only pre-impression features on each wave, including the fit wave.
    contenders = (frame.filter((pl.col("rank") > 10) & pl.col("raw_old_only"))
                  .sort("feed_id", "production_rank", "rank", descending=[False, True, False]))
    chosen = contenders.group_by("feed_id").agg(
        pl.col("item_id").first().alias("challenger_id"), pl.col("rank").first().alias("challenger_rank"),
        pl.len().cast(pl.UInt16).alias("challenger_count"),
    )
    archive = pl.read_parquet(CHOICES, columns=["feed_id", "production_id"]).sort("feed_id")
    restored = (feeds.filter(~old).select("feed_id").join(chosen, on="feed_id", how="left", validate="1:1")
                .select("feed_id", pl.col("challenger_id").fill_null(-1).alias("production_id")).sort("feed_id"))
    if not restored.equals(archive):
        raise ValueError("Selected IDs including abstentions disagree with old_interest_tenth")
    rows = (frame.join(chosen, on="feed_id", validate="m:1")
            .filter((pl.col("rank") >= 10) & (pl.col("rank") <= pl.col("challenger_rank")))
            .join(feeds.select("feed_id", "inv_ideal", "fold"), on="feed_id", validate="m:1")
            .with_columns((pl.col("item_id") == pl.col("challenger_id")).alias("is_challenger"),
                          pl.when(old).then(pl.col("target")*pl.col("inv_ideal")).otherwise(-1.).alias("target_mass"))
            .drop("inv_ideal").sort("feed_id", "rank"))
    rank = rows["rank"].to_numpy().astype(np.int64)
    picked = rows["is_challenger"].to_numpy()
    after = np.where(picked, 10, rank + 1)
    delta = discount[after] - discount[rank]
    if (not np.array_equal(picked, rank == rows["challenger_rank"].to_numpy())
            or not np.array_equal(picked, delta > 0)):
        raise ValueError("Inconsistent insertion role or discount direction")
    rows = rows.with_columns(pl.Series("discount_delta", delta))
    lengths = rows.group_by("feed_id").agg(pl.len(), pl.col("challenger_rank").first(),
                                            pl.col("discount_delta").sum().alias("net_discount_change"))
    if (not (lengths["len"] == lengths["challenger_rank"]-9).all()
            or lengths["net_discount_change"].abs().max() > 1e-12):
        raise ValueError("Incomplete compared positions or discounts fail to telescope")
    cover = rows.group_by("wave").agg(pl.len().alias("affected_rows"), pl.col("feed_id").n_unique().alias("feeds"),
                                      pl.col("is_challenger").sum().alias("challengers")).sort("wave")
    expected = [5767, 1600, 3603]
    if cover["feeds"].to_list() != expected or cover["challengers"].to_list() != expected:
        raise ValueError("Unexpected count of eligible feeds")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".partial")
    rows.write_parquet(partial, compression="zstd")
    partial.replace(output)
    report = {
        "file_sha256": digest(output), "bytes": output.stat().st_size, "sources_sha256": hashes,
        "coverage": cover.to_dicts(), "candidate_features": FEATURES, "join_keys": ["feed_id", "item_id"],
        "time_cutoffs": {"fit_inclusive": FIT_END, "early_inclusive": TUNE_END},
        "fit_targets": "target_mass uses original full-feed IDCG, fit only; both target and target_mass use -1 on held.",
        "discount_delta": "discount(new rank) - discount(old rank). Positive on the fixed challenger, negative on shifted ads.",
        "candidate_selection": "Highest production_rank among raw_old_only with rank >10. Lower original r02 rank breaks a tie.",
    }
    (HERE / "inputs.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["coverage"]), "SHA256", report["file_sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WORK / "rows.parquet")
    materialize(parser.parse_args().output)
