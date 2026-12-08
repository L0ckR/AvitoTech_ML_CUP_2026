"""Fixed, no-training screen of additional production-derived item priors."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluate import ranking_metrics

HERE = Path(__file__).resolve().parent
KEYS = ["feed_id", "item_id"]


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def holm(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    corrected = np.minimum(1, np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    out = np.empty_like(corrected)
    out[order] = corrected
    return out


def feed_ndcg(feed, target, score):
    order = np.lexsort((target, -np.asarray(score, dtype=np.float32), feed))
    groups, labels = feed[order], target[order]
    starts = np.r_[0, np.flatnonzero(np.diff(groups)) + 1]
    sizes = np.diff(np.r_[starts, len(groups)])
    positions = np.arange(len(groups)) - np.repeat(starts, sizes)
    discounts = 1 / np.log2(np.arange(sizes.max()) + 2)
    positive_count = np.add.reduceat(labels, starts).astype(int)
    ideal = np.r_[0., discounts.cumsum()][positive_count]
    dcg = np.add.reduceat(discounts[positions] * labels, starts)
    return groups[starts], np.divide(dcg, ideal, out=np.ones_like(dcg), where=ideal > 0)


def unique_scores(frame, primary):
    return (
        frame.select(*KEYS, "score").with_columns(pl.Series("_primary", primary))
        .sort(["feed_id", "_primary", "score", "item_id"], descending=[False, False, False, True])
        .with_columns(pl.int_range(1, pl.len() + 1).over("feed_id").cast(pl.Float32).alias("_ordinal"))
        .sort(KEYS)["_ordinal"].to_numpy()
    )


def clustered_statistics(deltas, users, feed_ids, config):
    clusters = np.where(users > 0, users, -feed_ids.astype(np.int64) - 1)
    inverse = np.unique(clusters, return_inverse=True)[1]
    sizes = np.bincount(inverse)
    sums = np.stack([np.bincount(inverse, weights=deltas[:, i]) for i in range(deltas.shape[1])], axis=1)
    observed = deltas.mean(axis=0)
    rng = np.random.default_rng(config["seed"])
    estimates = []
    for start in range(0, config["bootstrap_replicates"], 128):
        count = min(128, config["bootstrap_replicates"] - start)
        sampled = rng.integers(len(sizes), size=(count, len(sizes)))
        estimates.append(sums[sampled].sum(axis=1) / sizes[sampled].sum(axis=1)[:, None])
    bounds = np.quantile(np.concatenate(estimates), [.025, .975], axis=0)
    exceedances = np.zeros(len(observed), dtype=np.int64)
    for start in range(0, config["signflip_replicates"], 128):
        count = min(128, config["signflip_replicates"] - start)
        signs = rng.integers(2, size=(count, len(sizes)), dtype=np.int8) * 2 - 1
        draws = (signs @ sums) / len(feed_ids)
        exceedances += np.sum(np.abs(draws) >= np.abs(observed)[None, :] - 1e-15, axis=0)
    p_values = (exceedances + 1) / (config["signflip_replicates"] + 1)
    return bounds, p_values, len(sizes)


def main():
    started = time.monotonic()
    protocol_path = HERE / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    parts = [Path(protocol["production"]["directory"]) / name for name in protocol["production"]["parts"]]
    assert len(parts) == 64
    old_part_indices = {0, 32, 129, 174, 277, 280, 387, 450}
    new_part_indices = {int(p.name.split("-")[1]) for p in parts}
    old = pl.read_parquet(ROOT / protocol["old_priors"], columns=["item_id", "item_log_views", "item_engagement"])
    source = pl.scan_parquet(parts)
    inventory = source.select(pl.len().alias("rows"), pl.col("feed_id").n_unique().alias("feeds"),
                              pl.col("timestamp").min().alias("timestamp_min"),
                              pl.col("timestamp").max().alias("timestamp_max")).collect(engine="streaming").row(0, named=True)
    assert inventory["timestamp_max"] < 1790024448
    # Only unlabeled keys are read before the production aggregates are built.
    prediction_path = Path(protocol["baseline_predictions"])
    candidates = pl.read_parquet(prediction_path, columns=KEYS)
    candidate_items = candidates.select("item_id").filter(pl.col("item_id") > 0).unique()
    position = source.group_by("pos").agg(
        pl.len().alias("views"), pl.col("target").sum().alias("positives")
    ).with_columns(((pl.col("positives") + .4) / (pl.col("views") + 20)).alias("expected")).collect(engine="streaming")
    position.sort("pos").write_csv(HERE / "position_rates64.csv")
    expanded = (
        source.select("item_id", "pos", "target")
        .join(candidate_items.lazy(), on="item_id", how="semi")
        .join(position.select("pos", "expected").lazy(), on="pos", how="left", nulls_equal=True)
        .group_by("item_id").agg(pl.len().alias("views64"), pl.col("target").sum().alias("positives64"),
                                 pl.col("expected").sum().alias("expected64"))
        .with_columns(((pl.col("positives64") + 1) / (pl.col("expected64") + 1)).alias("engagement64"))
        .collect(engine="streaming")
    )
    expanded.write_parquet(HERE / "candidate_item_priors64.parquet", compression="zstd")
    print(json.dumps({"stage": "priors_built", "inventory": inventory, "candidate_items_seen": len(expanded),
                      "elapsed_s": round(time.monotonic() - started, 2)}), flush=True)
    metadata = pl.read_parquet(sorted(Path('/tmp/avito-model-plan/real_val/impressions').glob('*.parquet')),
                               columns=["feed_id", "user_id", "timestamp"])
    frame = (
        pl.read_parquet(prediction_path).join(metadata, on="feed_id", validate="m:1")
        .join(expanded, on="item_id", how="left", validate="m:1")
        .join(old, on="item_id", how="left", validate="m:1")
        .with_columns(pl.col("views64").fill_null(0), pl.col("engagement64").fill_null(1),
                      pl.col("item_log_views").fill_null(0), pl.col("item_engagement").fill_null(1))
        .with_columns((pl.col("item_log_views").exp() - 1).round().cast(pl.Int64).alias("views8"),
                      pl.col("engagement64").log().alias("expanded_log_engagement"),
                      (pl.col("engagement64").log() - pl.col("item_engagement").log()).alias("log_engagement_delta"))
        .sort(KEYS)
    )
    assert frame.select(pl.struct(KEYS).n_unique()).item() == len(frame) == 662210
    assert frame["engagement64"].is_finite().all() and frame["log_engagement_delta"].is_finite().all()
    rank_base = unique_scores(frame, frame["score"].to_numpy()).astype(np.float64)
    size = frame.select(pl.len().over("feed_id")).to_series().to_numpy()
    feed, target = (frame[key].to_numpy() for key in ["feed_id", "target"])
    scores = {}
    for recipe in protocol["recipes"]:
        signal_rank = frame.select(pl.col(recipe["signal"]).rank("average").over("feed_id")).to_series().to_numpy()
        primary = ((1 - recipe["weight"]) * rank_base + recipe["weight"] * signal_rank) / size
        scores[recipe["id"]] = unique_scores(frame, primary)
    statistics = []
    for split, is_tune, expected in [("tuning", True, .3676978899009708), ("late", False, .3676320836169139)]:
        mask = frame["tuning"].to_numpy() == is_tune
        subset = frame.filter(pl.col("tuning") == is_tune)
        ids, baseline = feed_ndcg(feed[mask], target[mask], subset["score"].to_numpy())
        assert abs(baseline.mean() - expected) < 1e-12
        official = ranking_metrics(feed[mask], target[mask], subset["score"].to_numpy())["ndcg"]
        assert abs(official - baseline.mean()) < 1e-12
        users = subset.select("feed_id", "user_id").unique().sort("feed_id")
        assert np.array_equal(ids, users["feed_id"].to_numpy())
        values = np.stack([feed_ndcg(feed[mask], target[mask], scores[r["id"]][mask])[1]
                           for r in protocol["recipes"]], axis=1)
        bounds, p_values, clusters = clustered_statistics(values - baseline[:, None], users["user_id"].to_numpy(), ids,
                                                          protocol["inference"])
        for index, recipe in enumerate(protocol["recipes"]):
            delta = values[:, index] - baseline
            statistics.append({"recipe": recipe["id"], "split": split, "feeds": len(ids), "user_clusters": clusters,
                               "baseline_ndcg": float(baseline.mean()), "recipe_ndcg": float(values[:, index].mean()),
                               "delta_ndcg": float(delta.mean()), "ci95_low": float(bounds[0, index]),
                               "ci95_high": float(bounds[1, index]), "p_signflip": float(p_values[index]),
                               "improved_feeds": int((delta > 1e-12).sum()), "degraded_feeds": int((delta < -1e-12).sum())})
    p_replication = [max(row["p_signflip"] for row in statistics if row["recipe"] == recipe["id"])
                     for recipe in protocol["recipes"]]
    adjusted = holm(p_replication)
    decisions = []
    for index, recipe in enumerate(protocol["recipes"]):
        both_positive = all(row["delta_ndcg"] > 0 for row in statistics if row["recipe"] == recipe["id"])
        decisions.append({"recipe": recipe["id"], "p_replication": p_replication[index],
                          "p_replication_holm": float(adjusted[index]), "both_positive": both_positive,
                          "passes_frozen_rule": bool(both_positive and adjusted[index] < .05)})
    coverage = {}
    for label, subset in [("candidate_rows", frame), ("unique_candidate_items", frame.unique("item_id"))]:
        coverage[label] = {"count": len(subset), "seen_in8": int((subset["views8"] > 0).sum()),
                           "seen_in64": int((subset["views64"] > 0).sum()),
                           "newly_seen": int(((subset["views8"] == 0) & (subset["views64"] > 0)).sum()),
                           "seen_in8_but_not64": int(((subset["views8"] > 0) & (subset["views64"] == 0)).sum()),
                           "views64_at_least5": int((subset["views64"] >= 5).sum()),
                           "views64_at_least20": int((subset["views64"] >= 20).sum()),
                           "views64_median": float(subset["views64"].median())}
    for row, adjusted_p in zip(statistics, holm([r["p_signflip"] for r in statistics])):
        row["p_holm_all8_split_tests"] = float(adjusted_p)
    pl.DataFrame(statistics).write_csv(HERE / "statistics.csv")
    pl.DataFrame(decisions).write_csv(HERE / "decisions.csv")
    provenance = {"protocol_sha256": digest(protocol_path), "code_sha256": digest(__file__),
                  "baseline_prediction_sha256": digest(prediction_path), "old_prior_sha256": digest(ROOT / protocol["old_priors"]),
                  "production_inventory": inventory,
                  "old_prior_source_part_indices": sorted(old_part_indices),
                  "source_overlap_part_indices": sorted(old_part_indices & new_part_indices),
                  "old_prior_source_parts_absent_from64": sorted(old_part_indices - new_part_indices),
                  "production_parts": [{"name": p.name, "bytes": p.stat().st_size, "sha256": digest(p)} for p in parts]}
    result = {"state": "completed", "no_models_trained": True, "provenance": provenance, "coverage": coverage,
              "statistics": statistics, "decisions": decisions, "limitations": [*protocol["limitations"],
                  "The available 64-shard sample overlaps only 2 of the old 8 source shards; this is a larger production sample, not a nested union containing every old prior source."],
              "elapsed_s": round(time.monotonic() - started, 2)}
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"coverage": coverage, "statistics": statistics, "decisions": decisions,
                      "elapsed_s": result["elapsed_s"]}, indent=2))


if __name__ == "__main__":
    main()
