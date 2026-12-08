"""Measure the released history ensemble against our scored model on the author's rare-item cohort."""
import hashlib
import json
from pathlib import Path

import polars as pl


HERE = Path(__file__).resolve().parent
SOURCE = (HERE.parents[1] / "experiments/target_039/large_signal_search"
          / "retrieved_history_ranker/weight_average/segment_gap")


def checked_frame(filename, receipt, field):
    path = SOURCE / filename
    expected = json.loads((SOURCE / receipt).read_text())[field]
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Archive changed: {filename}")
    return pl.read_parquet(path)


def main():
    feeds = checked_frame("per-feed.parquet", "comparison.json", "per_feed_evidence_sha")
    counts = checked_frame("count-segments.parquet", "count-inputs.json", "output_sha")
    joined = feeds.join(counts.select("feed_id", "highest_positive_history_count"),
                        on="feed_id", how="inner", validate="1:1")
    if joined.height != 14_423 or joined["highest_positive_history_count"].min() < 0:
        raise ValueError("Incomplete official validation archive")
    frequency = pl.col("highest_positive_history_count")
    joined = joined.with_columns(
        pl.when(frequency == 0).then(pl.lit("zero"))
        .when(frequency <= 10).then(pl.lit("one_to_ten"))
        .otherwise(pl.lit("above_ten")).alias("bucket"),
        (pl.col("issued_swa512") - pl.col("public_kernel")).alias("delta"),
    )
    anchor = json.loads((SOURCE.parent / "mean512-vs-public-kernel.json").read_text())
    result = {}
    for wave, reference in anchor["chronological_waves"].items():
        current = joined.filter(pl.col(wave))
        if (current.height != reference["feeds"] or current["delta"].null_count()
                or abs(current["delta"].mean() - reference["delta"]) > 1e-12):
            raise ValueError(f"Scored public and candidate recipes differ in {wave}")
        result[wave] = current.group_by("bucket").agg(
            pl.len().alias("feeds"),
            pl.col("public_kernel").mean(),
            pl.col("issued_swa512").mean(),
            pl.col("delta").mean(),
            (pl.col("delta").sum() / current.height).alias("contribution_to_whole_wave"),
        ).sort("bucket").to_dicts()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
