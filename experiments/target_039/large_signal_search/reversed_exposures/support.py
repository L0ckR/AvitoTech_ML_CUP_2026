"""Count all logged co-exposures for the exact candidate pairs, including two negatives."""
import json
import numpy as np
import polars as pl
from .choices import ROSTER,CUT,WORK,snapshots


def main():
    panel=pl.read_parquet(WORK/"panel.parquet")
    edges=panel.select("key","split","category_id").unique().with_columns(
        (pl.col("key")//(2**32)).cast(pl.Int64).alias("a"),(pl.col("key")%(2**32)).cast(pl.Int64).alias("b"))
    nodes=pl.concat([edges["a"],edges["b"]]).unique()
    paths=sorted(json.loads(ROSTER.read_text()).values())
    users,_=snapshots(paths)
    batches=[]
    for path in paths:
        d=(pl.scan_parquet(path).filter(pl.col("feed_id").is_in(users["feed_id"].implode()))
           .select("feed_id","timestamp","item_id","category_id","pos","target").with_columns(pl.col("pos").list.max().alias("maxpos"))
           .explode("item_id","pos","target","category_id").filter(pl.col("item_id").is_in(nodes.implode()))
           .filter(pl.len().over("feed_id","item_id")==1).filter(pl.col("maxpos")-pl.col("pos")>=4)
           .with_columns(pl.when(pl.col("timestamp")<CUT).then(pl.lit("train")).otherwise(pl.lit("held")).alias("split"))
           .collect())
        pairs=(d.rename({"item_id":"a"}).join(edges,on=["a","category_id","split"])
                .join(d.select("feed_id",pl.col("item_id").alias("b"),pl.col("pos").alias("p2"),pl.col("target").alias("t2")),on=["feed_id","b"]))
        batches.append(pairs.select("key","split","feed_id","timestamp","pos","p2","target","t2"))
    pairs=pl.concat(batches)
    summary=(pairs.group_by("key","split").agg(pl.len().alias("n"),(pl.col("pos")<pl.col("p2")).sum().alias("f"))
             .with_columns((pl.min_horizontal("f",pl.col("n")-pl.col("f"))>=2).and_((pl.col("f")/pl.col("n")).is_between(.2,.8)).alias("supported")))
    assert len(summary)==len(edges) and summary["n"].min()>=2
    summary.write_parquet(WORK/"support.parquet")
    print(summary.group_by("split").agg(pl.len(),pl.col("supported").sum(),pl.col("n").sum()),flush=True)


if __name__=="__main__":main()
