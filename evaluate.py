"""Competition NDCG and prediction coverage checks."""

from pathlib import Path

import numpy as np
import polars as pl


def ranking_metrics(feed_ids, targets, scores) -> dict[str, int | float]:
    """Average NDCG across complete feeds, using the submitted score precision."""
    feed_ids = np.asarray(feed_ids)
    targets = np.asarray(targets)
    scores = np.asarray(scores, dtype=np.float32)
    if feed_ids.ndim != 1 or feed_ids.shape != targets.shape or feed_ids.shape != scores.shape:
        raise ValueError("Feed IDs, targets and scores must be aligned one-dimensional arrays")
    if not len(feed_ids) or not np.issubdtype(feed_ids.dtype, np.integer):
        raise ValueError("Ranking metrics require at least one row with an integer feed ID")
    if not np.all((targets == 0) | (targets == 1)) or not np.isfinite(scores).all():
        raise ValueError("Targets must be binary and scores finite")

    # The scorer ranks negatives first when predictions have the same score.
    order = np.lexsort((targets, -scores, feed_ids))
    sorted_feeds, ranked = feed_ids[order], targets[order]
    starts = np.r_[0, np.flatnonzero(sorted_feeds[1:] != sorted_feeds[:-1]) + 1]
    lengths = np.diff(np.r_[starts, len(ranked)])
    ranks = np.arange(len(ranked)) - np.repeat(starts, lengths)
    positives = np.add.reduceat(ranked, starts, dtype=np.int64)
    discounts = 1 / np.log2(np.arange(lengths.max(), dtype=np.float64) + 2)
    ideal_dcg = np.r_[0.0, discounts.cumsum()]
    gains = discounts[ranks] * ranked

    metrics = {"rows": len(ranked), "groups": len(starts), "positives": int(positives.sum())}
    for name, cutoff in (("ndcg", len(discounts)), ("ndcg_at_30", 30), ("ndcg_at_10", 10)):
        gains[ranks >= cutoff] = 0
        actual = np.add.reduceat(gains, starts)
        ideal = ideal_dcg[np.minimum(positives, cutoff)]
        per_feed = np.divide(actual, ideal, out=np.ones_like(actual), where=ideal > 0)
        metrics[name] = float(per_feed.mean())
    return metrics


def write_submission(predictions: pl.DataFrame, template: Path, output: Path) -> None:
    """Write finite float32 predictions with exactly the template's candidate keys."""
    keys = ["feed_id", "item_id"]
    expected = pl.read_parquet(template, columns=keys)
    if not len(expected) or len(expected) != len(predictions):
        raise ValueError("Predictions must have the same nonzero row count as the template")
    if not all(predictions.schema[key].is_integer() for key in keys):
        raise ValueError("Prediction keys must be integers")
    predictions = predictions.select(pl.col(keys).cast(pl.Int32), pl.col("score").cast(pl.Float32))
    if not predictions.select(pl.col("score").is_finite().fill_null(False).all()).item():
        raise ValueError("Prediction scores must be finite and non-null")
    submission = expected.join(predictions, on=keys, how="left", validate="1:1")
    if submission["score"].null_count():
        raise ValueError("Prediction keys must match the template")
    submission.write_parquet(output, compression="zstd")


def blend_rank_predictions(base: pl.DataFrame, neural: pl.DataFrame, weight: float) -> pl.DataFrame:
    """Mix within-feed ranks, resolving ties by neural score then item ID.

    Both inputs must contain exactly the same candidate keys. Higher scores are
    better. This is the same keyed recipe used for neural validation selection.
    """
    if not 0 <= weight <= 1 or len(base) != len(neural):
        raise ValueError("Invalid blend weight or candidate count")
    keys = ["feed_id", "item_id"]
    frame = base.select(*keys, pl.col("score").alias("base")).join(
        neural.select(*keys, pl.col("score").alias("neural")), on=keys,
        how="left", validate="1:1",
    )
    if not frame.select(pl.all_horizontal(pl.col("base", "neural").is_finite().fill_null(False)).all()).item():
        raise ValueError("Blend inputs must have matching keys and finite scores")
    return (
        frame.sort(["feed_id", "item_id"], descending=[False, True])
        .with_columns(
            (((pl.col("base").rank("ordinal").over("feed_id").cast(pl.Float32)
               * pl.lit(1 - weight, dtype=pl.Float32)).cast(pl.Float64) / pl.len().over("feed_id"))
             + ((pl.col("neural").rank("ordinal").over("feed_id").cast(pl.Float32)
                 * pl.lit(weight, dtype=pl.Float32)).cast(pl.Float64) / pl.len().over("feed_id")))
            .cast(pl.Float32).alias("primary")
        )
        .sort(["feed_id", "primary", "neural", "item_id"], descending=[False, False, False, True])
        .with_columns(pl.int_range(1, pl.len() + 1).over("feed_id").cast(pl.Float32).alias("score"))
        .select(*keys, "score")
    )
