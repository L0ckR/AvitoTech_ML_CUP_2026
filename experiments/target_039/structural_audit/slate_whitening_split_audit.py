from datetime import datetime, timezone
from pathlib import Path

import polars as pl

ROOTS = {
    "val": Path("/tmp/avito-model-plan/real_val/impressions"),
    "test": Path("/tmp/avito-ml-cup-2026/neural-raw/test/impressions"),
}
FIT_END, TUNE_END = 1790110848, 1790233728

def dt(ts):
    return str(datetime.fromtimestamp(ts, timezone.utc))

for name, root in ROOTS.items():
    source = pl.scan_parquet(sorted(root.glob("*.parquet")))
    n = "item_id"; event="history__item_id"; hi = "history__item_id__embedding_idx"; ci = "item_id__embedding_idx"
    fields = [
        "feed_id", "timestamp", "user_id",
        pl.col(n).list.len().alias("candidate"),
        pl.col(event).list.len().alias("history"),
        pl.col(event).list.eval(pl.element().filter(pl.element() > 0)).list.n_unique().alias("unique_history_id"),
        pl.col(hi).list.eval(pl.element() < 0).list.sum().alias("missing_history_vector"),
        pl.col(ci).list.eval(pl.element() < 0).list.sum().alias("missing_candidate_vector"),
        pl.col("user_embedding").list.eval(pl.element()!=0).list.any().alias("user_vector"),
        pl.col(n).list.set_intersection(pl.col(event)).list.eval(pl.element()>0).list.sum().alias("exact_id_overlap"),
        *( (pl.col("target").list.sum().alias("positive_count"),) if name=="val" else () ),
    ]
    t=source.select(*fields).collect()
    if name=="val":
        split = {"fit":pl.col("timestamp")<=FIT_END,
                 "tune":pl.col("timestamp").is_between(FIT_END,TUNE_END,closed="right"),
                 "late":pl.col("timestamp")>TUNE_END}
    else:
        timestamps=t.group_by("timestamp").len().sort("timestamp").with_columns(pl.col("len").cum_sum().alias("c"))
        through=timestamps.sort((pl.col("c")-0.30*len(t)).abs())[0,"timestamp"]
        split = {"public-approx":pl.col("timestamp")<=through, "private-approx":pl.col("timestamp")>through}
    for wave, pred in split.items():
        s=t.filter(pred)
        print(name,wave,dt(s["timestamp"].min()),dt(s["timestamp"].max()),
              s.select(
                  pl.len().alias("feeds"),
                  pl.col("candidate").sum(),
                  pl.col("history").mean(),
                  (pl.col("history")==256).sum().alias("history_saturated"),
                  (pl.col("history")>64).sum().alias("history_gt64"),
                  (pl.col("history")==0).sum().alias("history_empty"),
                  pl.col("unique_history_id").mean(),
                  (pl.col("user_id")<=0).sum().alias("anonymous_feeds"),
                  pl.col("missing_history_vector").sum(),
                  pl.col("missing_candidate_vector").sum(),
                  (~pl.col("user_vector")).sum().alias("user_vector_zero"),
                  (pl.col("exact_id_overlap")>0).sum().alias("feeds_with_exact_id_overlap"),
                  *((pl.col("positive_count").sum(),(pl.col("positive_count")==1).sum().alias("singleton"),) if name=="val" else ()),
              ).to_dicts()[0], flush=True)
