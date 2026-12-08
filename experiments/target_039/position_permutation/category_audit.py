"""Check same-category neighbours independently of the position-score test."""
import json

import numpy as np
import polars as pl

from .score import HERE, SCORES, reference


def category_audit():
    per = pl.read_parquet(HERE / "per_feed.parquet")
    sample = per.filter((pl.col("feed_id") % 16 == 7) & pl.col("central80"))
    records = []
    rng = np.random.default_rng(921167)
    source_files = sorted((reference.PREPARED / "train").glob("*.parquet"))
    parts = sorted(SCORES.glob("part-*.parquet"))
    assert len(source_files) == len(parts) == 64
    for raw_path, score_path in zip(source_files, parts, strict=True):
        subset = pl.read_parquet(score_path).join(sample.select("feed_id", "length_band"), on="feed_id")
        raw = (pl.scan_parquet(raw_path).filter(pl.col("feed_id").is_in(subset["feed_id"].implode()))
               .group_by("feed_id").agg(pl.col("category_id").sort_by("pos")).collect())
        if len(raw) != len(subset):
            raise ValueError("Missing source categories for selected feed")
        subset = subset.join(raw, on="feed_id", validate="1:1").sort("feed_id")
        for feed, band, cat, ranks in subset.select("feed_id", "length_band", "category_id", "rank2").iter_rows():
            cat = np.asarray(cat)
            ranks = np.asarray(ranks, dtype=np.float64)
            assert len(cat) == len(ranks)
            if np.all(cat == cat[0]):
                continue
            n = len(cat)
            new_orders = rng.permuted(np.broadcast_to(np.arange(n, dtype=np.int32), (100, n)), axis=1)
            # 80 middle null draws under the same score. Break statistic ties independently.
            agreement = ranks[new_orders] @ np.arange(n, 0, -1, dtype=float)
            central = np.lexsort((rng.random(len(agreement)), agreement))[10:90]
            shuffled_cats = cat[new_orders[central]]
            real = float(np.mean(cat[1:] == cat[:-1]))
            null = float(np.mean(shuffled_cats[:, 1:] == shuffled_cats[:, :-1]))
            records.append((feed, band, real, null))
    stats = pl.DataFrame(records, schema=["feed_id", "length_band", "observed", "permuted"], orient="row")
    def compare(group):
        return {"feeds": group.height, "same_category_observed": group["observed"].mean(),
                "same_category_permuted": group["permuted"].mean(),
                "mean_paired_difference": (group["observed"] - group["permuted"]).mean()}
    return {
        "sample": "Selected central80, feed_id % 16 == 7. One-category feeds excluded from comparison.",
        "sample_selected": sample.height, "single_category_feeds": sample.height - stats.height,
        "reference": "100 new within-feed shuffles per slate, keeping the 80 central by position-score agreement.",
        "all": compare(stats),
        "by_size": {k[0]: compare(v) for k, v in stats.group_by("length_band")},
    }


if __name__ == "__main__":
    report = category_audit()
    (HERE / "category_audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))
