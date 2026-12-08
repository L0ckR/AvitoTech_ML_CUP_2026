"""Export the predeclared conservative feed list and summarize calendar-day stability."""
import hashlib
import json

import polars as pl

from .score import HERE, reference


def export():
    per_path = HERE / "per_feed.parquet"
    results = json.loads((HERE / "results.json").read_text())
    if hashlib.sha256(per_path.read_bytes()).hexdigest() != results["per_feed_sha256"]:
        raise ValueError("Feed statistics differ from the published analysis")
    per = pl.read_parquet(per_path).sort("feed_id")
    if per["feed_id"].n_unique() != len(per):
        raise ValueError("Duplicated feed identifier")
    eligible = [b for b, row in results["by_size"].items() if row["mixed_25_rejection"] >= .8]
    should_pass = per["central80"] & per["length_band"].is_in(eligible)
    if not (should_pass == per["conservative"]).all():
        raise ValueError("Selection does not agree with declared thresholds")
    selected = per.filter(should_pass).select("feed_id", "size", "length_band", "timestamp")
    if len(selected) != results["conservative_feeds"] or selected["size"].sum() != results["conservative_candidates"]:
        raise ValueError("Output feed or candidate counts differ from analysis")
    destination = HERE / "training_feeds.parquet"
    selected.write_parquet(destination, compression="zstd")
    if not selected.equals(pl.read_parquet(destination)):
        raise ValueError("Saved training list differs from selection")
    # Read outcomes only after sealing the list, to count supervision available to a later pilot.
    positives = (pl.scan_parquet(str(reference.PREPARED / "train/*.parquet"))
                 .filter(pl.col("feed_id").is_in(selected["feed_id"].implode()))
                 .group_by("feed_id").agg(pl.len().alias("size"), pl.col("target").cast(pl.Int64).sum().alias("positive"))
                 .sort("feed_id").collect())
    if not positives.select("feed_id", "size").equals(selected.select("feed_id", "size")):
        raise ValueError("Selected feed sizes differ from raw training labels")
    daily = (per.with_columns(pl.from_epoch("timestamp").dt.date().cast(pl.String).alias("date_utc"))
             .group_by("date_utc").agg(pl.len().alias("feeds"), pl.col("paired_win").mean().alias("ab_accuracy"),
                                       pl.col("central80").sum().alias("broad"), pl.col("conservative").sum().alias("conservative"))
             .sort("date_utc"))
    return {"feed_list": destination.name, "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            "feeds": len(selected), "candidates": selected["size"].sum(), "post_selection_positives": positives["positive"].sum(),
            "post_selection_feeds_with_positives": int((positives["positive"] > 0).sum()),
            "selected_bands": eligible, "day": daily.to_dicts()}


if __name__ == "__main__":
    report = export()
    (HERE / "selection.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))
