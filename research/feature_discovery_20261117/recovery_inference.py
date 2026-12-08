"""Frozen-model inference with past-only recovery of missing history embeddings."""

import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ.setdefault("POLARS_MAX_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np
import polars as pl
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from neural_data import FeedData
from neural_model import HistoryRanker
from neural_train import FIT_END, TUNE_END, predictions
from direct_ndcg import ndcg, paired_stats, holm
from discover import RAW_TRAIN, RAW_VAL, PREDICTIONS, embeddings, digest, save_json


def query_past_map(wanted):
    files = sorted((RAW_TRAIN / "impressions").glob("*.parquet"))
    source = pl.scan_parquet(files)
    timestamp = int(source.select(pl.col("timestamp").max()).collect().item())
    assert timestamp < 1790024448
    arrays = []
    for prefix in ("", "history__"):
        item, index = prefix + "item_id", prefix + "item_id__embedding_idx"
        arrays.append(source.select(item, index).explode(item, index).select(
            pl.col(item).alias("item_id"), pl.col(index).alias("train_index"))
            .filter((pl.col("item_id") > 0) & (pl.col("train_index") >= 0))
            .join(wanted.lazy(), on="item_id", how="semi"))
    mapping = pl.concat(arrays).group_by("item_id").agg(
        pl.col("train_index").min().alias("train_index"), pl.col("train_index").max().alias("_max")
    ).collect(engine="streaming")
    assert (mapping["train_index"] == mapping["_max"]).all()
    return mapping.drop("_max"), {"shards": len(files), "max_timestamp": timestamp,
                                  "requested_missing_item_ids": len(wanted),
                                  "mapped_item_ids": len(mapping),
                                  "raw_parts": [{"name": p.name, "sha256": digest(p)} for p in files]}


def recompute_numeric(data, index):
    candidates = data.items[data.offsets[index]:data.offsets[index + 1]].numpy().astype(np.float32)
    candidate_norms = np.linalg.norm(candidates, axis=1)
    candidates /= np.where(candidate_norms > 0, candidate_norms, 1)[:, None]
    start, end = data.history_offsets[index:index + 2]
    history = data.history_items[start:min(end, start + 32)].numpy().astype(np.float32)
    norms = np.linalg.norm(history, axis=1)
    present = norms > 0
    if not present.any():
        return np.zeros((len(candidates), 2), dtype=np.float32)
    history = history[present] / norms[present, None]
    similarities = np.einsum("ij,kj->ik", candidates, history)
    return np.stack((similarities.max(axis=1), similarities.mean(axis=1)), axis=1)


def main():
    protocol_path = HERE / "protocol_embedding_recovery.json"
    protocol = json.loads(protocol_path.read_text())
    checkpoint_path = ROOT / protocol["baseline_checkpoint"]
    assert digest(checkpoint_path) == protocol["baseline_checkpoint_sha256"]
    if not torch.cuda.is_available():
        raise RuntimeError("This inference audit expects the authorized local GPU")
    torch.set_num_threads(4)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    data = FeedData(RAW_VAL, history_limit=checkpoint["model_params"]["history_limit"],
                    features=Path('/tmp/avito-ml-cup-2026/prep-r01-output/features/val'),
                    feature_names=checkpoint["feature_names"], prior_table=ROOT / 'solution/item_priors.parquet')
    data.set_normalization(checkpoint["normalization"])
    model = HistoryRanker(**checkpoint["model_params"]).cuda().eval()
    model.load_state_dict(checkpoint["state_dict"])
    args = SimpleNamespace(batch_size=64, device="cuda")
    stamps = data.feeds["timestamp"].to_numpy()
    slices = [(True, np.flatnonzero((stamps > FIT_END) & (stamps <= TUNE_END))),
              (False, np.flatnonzero(stamps > TUNE_END))]

    def score():
        return pl.concat([predictions(model, data, indices, args).with_columns(pl.lit(is_tune).alias("tuning"))
                          for is_tune, indices in slices]).sort("feed_id", "item_id")

    baseline = score()
    reference = pl.read_parquet(PREDICTIONS).sort("feed_id", "item_id")
    assert baseline.select("feed_id", "item_id", "target", "tuning").equals(reference.select("feed_id", "item_id", "target", "tuning"))
    max_score_difference = float(np.max(np.abs(baseline["score"].to_numpy() - reference["score"].to_numpy())))
    assert max_score_difference == 0, f"Baseline inference changed: {max_score_difference}"
    raw = pl.read_parquet(sorted((RAW_VAL / "impressions").glob("*.parquet")),
                          columns=["feed_id", "timestamp", "history__item_id", "history__item_id__embedding_idx"]).sort("timestamp", "feed_id")
    assert raw["feed_id"].equals(data.feeds["feed_id"])
    history = raw.select("feed_id", pl.col("history__item_id", "history__item_id__embedding_idx")
                         .list.head(checkpoint["model_params"]["history_limit"]))
    history = history.filter(pl.col("history__item_id").list.len() > 0).explode("history__item_id", "history__item_id__embedding_idx")
    history = history.with_row_index("event_index")
    assert len(history) == len(data.history_items)
    missing = history.filter((pl.col("history__item_id__embedding_idx") < 0) & (pl.col("history__item_id") > 0))
    wanted = missing.select(pl.col("history__item_id").alias("item_id")).unique()
    mapping, map_report = query_past_map(wanted)
    recovered = missing.join(mapping, left_on="history__item_id", right_on="item_id", how="inner", validate="m:1")
    event_indices = recovered["event_index"].to_numpy().astype(np.int64)
    positions = event_indices - data.history_offsets[np.searchsorted(data.history_offsets[1:], event_indices, side="right")]
    feature_indices = [data.feature_names.index(name) for name in ("history_cosine_max", "history_cosine_mean")]
    affected_numeric_feeds = np.unique(np.searchsorted(data.history_offsets[1:], event_indices[positions < 32], side="right"))
    parity_difference = 0.
    for index in affected_numeric_feeds:
        values = recompute_numeric(data, index)
        original = data.features[data.offsets[index]:data.offsets[index + 1], feature_indices].numpy()
        parity_difference = max(parity_difference, float(np.max(np.abs(values - original))))
    assert parity_difference < 5e-6, f"Numeric feature reconstruction differs: {parity_difference}"
    train_vectors = embeddings(RAW_TRAIN)
    replacements = np.array(train_vectors[recovered["train_index"].to_numpy()], copy=True)
    assert not data.history_items[event_indices].any()
    data.history_items[event_indices] = torch.from_numpy(replacements)
    results = {protocol["variants"][0]["id"]: score()}
    for index in affected_numeric_feeds:
        values = recompute_numeric(data, index)
        rows = slice(data.offsets[index], data.offsets[index + 1])
        data.features[rows, feature_indices] = torch.from_numpy(values)
    results[protocol["variants"][1]["id"]] = score()
    metadata = data.feeds.select("feed_id", "user_id")
    affected_ids = set(recovered["feed_id"].to_list())
    numeric_ids = set(data.feeds[affected_numeric_feeds]["feed_id"].to_list())
    table = baseline.join(metadata, on="feed_id", validate="m:1")
    ids = list(results)
    for name, frame in results.items():
        assert frame.select("feed_id", "item_id", "target", "tuning").equals(reference.select("feed_id", "item_id", "target", "tuning"))
        frame.write_parquet(HERE / f"{name}_predictions.parquet", compression="zstd")
        table = table.join(frame.select("feed_id", "item_id", pl.col("score").alias(name)),
                           on=["feed_id", "item_id"], validate="1:1")
    per_feed = []
    for part in table.partition_by("feed_id", maintain_order=True):
        fid = part["feed_id"][0]
        items, labels = part["item_id"].to_numpy(), part["target"].to_numpy()
        order = lambda column: np.lexsort((items, -part[column].to_numpy()))
        uid = part["user_id"][0]
        row = {"feed_id": fid, "user_cluster": uid if uid > 0 else -fid - 1,
               "tuning": part["tuning"][0], "baseline": ndcg(labels, order("score")),
               "history_recovered": fid in affected_ids, "numeric_recovered": fid in numeric_ids}
        row.update({name: ndcg(labels, order(name)) for name in ids})
        per_feed.append(row)
    per_feed = pl.DataFrame(per_feed)
    per_feed.write_parquet(HERE / "recovery_per_feed.parquet", compression="zstd")
    statistics = []
    for split, mask in [("discovery_tune", True), ("replication_late", False)]:
        part = per_feed.filter(pl.col("tuning") == mask)
        base, values = part["baseline"].to_numpy(), part.select(ids).to_numpy()
        delta = values - base[:, None]
        effect, ci, p, adjusted, clusters = paired_stats(delta, part["user_cluster"].to_numpy())
        for index, name in enumerate(ids):
            statistics.append({"recipe": name, "split": split, "feeds": len(part), "user_clusters": clusters,
                               "baseline_ndcg": float(base.mean()), "recipe_ndcg": float(values[:, index].mean()),
                               "delta_ndcg": float(effect[index]), "ci95_low": float(ci[0, index]),
                               "ci95_high": float(ci[1, index]), "p_signflip": float(p[index]),
                               "improved_feeds": int((delta[:, index] > 0).sum()),
                               "degraded_feeds": int((delta[:, index] < 0).sum()),
                               "recovered_history_feeds": int(part["history_recovered"].sum()),
                               "recomputed_numeric_feeds": int(part["numeric_recovered"].sum())})
    p_rep = np.asarray([max(row["p_signflip"] for row in statistics if row["recipe"] == name) for name in ids])
    decisions = [{"recipe": name, "p_replication": float(p_rep[index]),
                  "p_replication_holm": float(holm(p_rep)[index]),
                  "both_positive": all(row["delta_ndcg"] > 0 for row in statistics if row["recipe"] == name)}
                 for index, name in enumerate(ids)]
    for decision in decisions:
        decision["passes_frozen_rule"] = decision["both_positive"] and decision["p_replication_holm"] < .05
    report = {"state": "completed", "no_models_trained": True, "checkpoint_sha256": digest(checkpoint_path),
              "protocol_sha256": digest(protocol_path), "source_sha256": digest(__file__), "past_map": map_report,
              "baseline_prediction_max_abs_difference": max_score_difference,
              "baseline_numeric_reconstruction_max_abs_difference": parity_difference,
              "all_val_recovered_events": len(recovered), "all_val_recovered_feeds": len(affected_ids),
              "all_val_recovered_latest32_events": int((positions < 32).sum()),
              "all_val_numeric_recomputed_feeds": len(numeric_ids),
              "statistics": statistics, "decisions": decisions, "limitations": protocol["limitations"]}
    pl.DataFrame(statistics).write_csv(HERE / "recovery_statistics.csv")
    save_json(HERE / "recovery_results.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
