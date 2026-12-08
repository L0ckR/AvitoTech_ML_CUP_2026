"""Secondary specificity checks on realized positions in all cache shards."""
import json
import numpy as np
import polars as pl

from measure import CACHE, OUT

def main():
    stats = []
    exact = []
    paths = sorted((CACHE / "train").glob("*.parquet"))
    for i,path in enumerate(paths):
        d = pl.read_parquet(path,columns=["feed_id","pos","target"])
        d = d.with_columns(pl.len().over("feed_id").cast(pl.Int16).alias("n"),
                           (pl.col("pos").max().over("feed_id")-pl.col("pos")).alias("raw_tail"),
                           pl.col("pos").filter(pl.col("target")==1).max().over("feed_id").alias("last_positive"))
        d = d.filter(pl.col("raw_tail") < 4).with_columns((pl.col("raw_tail")%2 == 0).alias("edge"))
        s = d.group_by("edge").agg(pl.len().alias("rows"),pl.col("target").sum().alias("hits"),
                               (pl.col("pos")==pl.col("last_positive")).sum().alias("last"))
        a = s.filter(pl.col("edge")).row(0,named=True)
        b = s.filter(~pl.col("edge")).row(0,named=True)
        stats.append({"discovery_pool":i<16,"shard":path.name,"edge_rows":a["rows"],"edge_hits":a["hits"],
                      "edge_last_hits":a["last"],"neighbor_rows":b["rows"],"neighbor_hits":b["hits"],
                      "raw_rate_diff": a["hits"]/a["rows"]-b["hits"]/b["rows"]})
        if i>=16:
            exact.append(d.group_by("pos","n","edge").agg(pl.col("target").sum().alias("hits"),pl.len().alias("rows")))
    g = pl.concat(exact).group_by("pos","n","edge").agg(pl.col("hits","rows").sum())
    a = g.filter(pl.col("edge")).drop("edge")
    b = g.filter(~pl.col("edge")).drop("edge")
    matched = a.join(b,on=["pos","n"],validate="1:1").filter((pl.col("rows")>=10)&(pl.col("rows_right")>=10))
    w = matched["rows"].to_numpy()
    e = np.average(matched["hits"]/matched["rows"],weights=w)
    c = np.average(matched["hits_right"]/matched["rows_right"],weights=w)
    out = {"all64":stats,"raw_rate_diff_range_all64":[min(s["raw_rate_diff"] for s in stats),max(s["raw_rate_diff"] for s in stats)],
           "heldout48_fraction_terminal_02_hits_latest_positive":
           sum(s["edge_last_hits"] for s in stats[16:])/sum(s["edge_hits"] for s in stats[16:]),
           "heldout48_same_abs_pos_and_feed_size_raw_tail":
           {"cells":len(matched),"edge_rows":int(w.sum()),"fraction_all_edge":w.sum()/a["rows"].sum(),
            "neighbor_rows":matched["rows_right"].sum(),"edge_ctr":e,"standardized_neighbor_ctr":c,"difference":e-c}}
    (OUT/"terminal_checks.json").write_text(json.dumps(out,indent=2)+"\n")

if __name__=="__main__":
    main()
