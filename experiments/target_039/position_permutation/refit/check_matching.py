"""Audit the two frozen training cohorts against raw labels and original positions."""
import json
from pathlib import Path

import numpy as np
import polars as pl


HERE = Path(__file__).resolve().parent
INVENTORY = Path("/tmp/avito-position-refit/raw-inventory.json")


def check():
    pairs = pl.read_parquet(HERE / "pairs.parquet")
    ids = pl.concat([pairs.select(pl.col(f"{arm}_feed_id").alias("feed_id"), pl.lit(arm).alias("arm"),
                                  pl.col(f"{arm}_size").alias("expected_n"), pl.col(f"{arm}_positives").alias("expected_k"))
                     for arm in ("selected", "control")])
    assert ids["feed_id"].n_unique() == 2 * 19223
    raw = list(json.loads(INVENTORY.read_text()).values())
    snapshots = (pl.scan_parquet(raw).filter(pl.col("feed_id").is_in(ids["feed_id"].implode()))
                 .select("feed_id", "target", "pos").collect().join(ids, on="feed_id", validate="1:1").sort("feed_id"))
    if len(snapshots) != len(ids):
        raise ValueError("Missing matched feed in raw training impressions")
    records = []
    for feed, labels, positions, arm, n, k in snapshots.iter_rows():
        y = np.asarray(labels)[np.argsort(positions)]
        if len(y) != n or int(y.sum()) != k or k == 0:
            raise ValueError(f"Training counts differ for feed {feed}")
        discount = 1 / np.log2(np.arange(n) + 2)
        records.append((arm, y[:10].sum(), k, float(y @ discount / discount[:k].sum())))
    per = pl.DataFrame(records, schema=["arm", "top10_positive", "positive", "position_ndcg"], orient="row")
    return {name[0]: {"feeds": len(group), "positives": group["positive"].sum(),
                      "positives_in_first_ten_surviving_positions": group["top10_positive"].sum(),
                      "mean_ndcg_of_shown_position": group["position_ndcg"].mean()}
            for name, group in per.group_by("arm")}


if __name__ == "__main__":
    report = check()
    (HERE / "raw-cohort-check.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report)
