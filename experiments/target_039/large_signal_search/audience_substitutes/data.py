"""Assemble pre-cutoff production impressions disjoint from the action donor bank."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from ..choice_expert.evaluate import RAW
from ..exact_covisits.recent.data import WORK as ACTIONS
from ..exact_covisits.recent.evaluate import arrays
from ..shared_assortment.stage import DONOR_END, FILES

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-audience-substitutes")
KEYS = ["feed_id", "item_id"]


def compile_inputs():
    WORK.mkdir(exist_ok=True)
    raw = pl.scan_parquet(str(RAW / "*.parquet"))
    val = (raw.select("feed_id", "item_id", "category_id")
           .explode("item_id", "category_id").sort(KEYS).collect())
    assert not val.select(KEYS).is_duplicated().any()
    keys, old, recent = arrays("val")
    assert keys.cast(val.select(KEYS).schema).equals(val.select(KEYS))
    novel = val.filter(~old & ~recent).filter((pl.col("item_id") > 0) & (pl.col("category_id") >= 0))
    target_item = (novel.group_by("item_id").agg(pl.col("category_id").n_unique().alias("category_count"),
                     pl.col("category_id").first()).filter(pl.col("category_count") == 1)
                   .select("item_id", "category_id").sort("item_id"))
    target_item.write_parquet(WORK / "query_items.parquet")
    target_item.to_numpy().astype("i4").tofile(WORK / "query.bin")
    officially_known = raw.select("user_id").filter(pl.col("user_id") > 0).unique().collect()["user_id"]
    act = pl.read_parquet(ACTIONS / "donors.parquet").sort("doc")
    assert act["timestamp"].min() >= DONOR_END and act["timestamp"].max() < raw.select(pl.col("timestamp").min()).collect().item()
    exclude = pl.concat([act["user_id"], officially_known]).unique()
    donor = (pl.scan_parquet(FILES).select("feed_id", "user_id", "timestamp", pl.col("item_id").list.len().alias("n"))
             .filter((pl.col("timestamp") < DONOR_END) & (pl.col("user_id") > 0)
                     & ~pl.col("user_id").is_in(exclude.implode())).sort("feed_id").collect())
    owner = np.unique(donor["user_id"])
    assert not np.intersect1d(owner, exclude).size and donor["feed_id"].n_unique() == len(donor)
    assert 0 < len(owner)-1 < np.iinfo("i4").max
    doc = donor.with_columns(pl.Series("viewer", np.searchsorted(owner, donor["user_id"]).astype("i4")))
    doc.write_parquet(WORK / "viewers.parquet")
    view = doc["viewer"].to_numpy()
    key = doc["feed_id"].to_numpy()
    owner.astype("i4").tofile(WORK / "users.bin")
    edges = 0
    with (WORK / "views.partial").open("wb") as out:
        for j, path in enumerate(FILES):
            d = pl.read_parquet(path, columns=["feed_id", "item_id", "category_id", "pos", "target"])
            loc = np.searchsorted(key, d["feed_id"].to_numpy()).clip(max=len(key)-1)
            valid = key[loc] == d["feed_id"].to_numpy()
            rows = (d.with_columns(pl.Series("viewer", view[loc])).filter(valid)
                    .select("feed_id", "viewer", "item_id", "category_id", "pos", "target")
                    .explode("item_id", "category_id", "pos", "target")
                    .with_columns(pl.when(pl.col("target") > 0).then(pl.col("pos")).max().over("feed_id").alias("last_action"))
                    .filter((pl.col("item_id") > 0) & pl.col("category_id").is_between(0, 63)
                            & (pl.col("pos") >= 0))
                    .with_columns((4 * pl.col("category_id").cast(pl.Int32)
                                   + 2 * (pl.col("pos") < 12).cast(pl.Int32)
                                   + (pl.col("pos") <= pl.col("last_action")).fill_null(False).cast(pl.Int32)).alias("meta")))
            rows.select("viewer", "item_id", "feed_id", "meta").to_numpy().astype("i4", copy=False).tofile(out)
            edges += len(rows)
            if (j + 1) % 128 == 0:
                print("source parts", j+1, "observed exposures", edges, flush=True)
    (WORK / "views.partial").replace(WORK / "views.bin")
    facts = {"shards": len(FILES), "independent_viewer_buyers": len(owner), "observed_source_feeds": len(doc),
             "source_buyer_disjoint_from_action_and_validation": True, "step_source_max_ts": donor["timestamp"].max(),
             "validation_min_ts": raw.select(pl.col("timestamp").min()).collect().item(),
             "strict_cutoff": DONOR_END, "action_donor_buyers": len(act), "action_donor_min_ts": act["timestamp"].min(),
             "action_donor_max_ts": act["timestamp"].max(), "actual_exposure_rows": edges,
             "query_item_ids": len(target_item), "ambiguous_query_item_category_ids_excluded":
                 novel["item_id"].n_unique() - len(target_item)}
    (WORK / "source.json").write_text(json.dumps(facts, indent=2) + "\n")
    print(facts, flush=True)


if __name__ == "__main__":
    compile_inputs()
