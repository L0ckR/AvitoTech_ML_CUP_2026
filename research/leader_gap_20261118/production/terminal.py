"""Production outcome associations with realized feed endpoints and a randomized placebo."""
import json
import numpy as np
import polars as pl

from measure import CACHE, OUT, RANKS, describe, percentile
from pathlib import Path

def count_values(v):
    return {str(int(k)):int(n) for k,n in zip(*np.unique(v,return_counts=True))}

def endpoint_rows():
    paths = sorted((CACHE / "train").glob("*.parquet"))[16:]
    sources = []
    feed_summaries = []
    exact = []
    tails = []
    for path in paths:
        d = pl.read_parquet(path,columns=["feed_id","user_id","target","pos"])
        d = d.with_columns(pl.len().over("feed_id").cast(pl.Int16).alias("n"),
                           pl.col("pos").max().over("feed_id").alias("mx"),
                           (pl.col("pos").rank("ordinal",descending=True).over("feed_id")-1).cast(pl.Int16).alias("tail"))
        d = d.with_columns((pl.col("mx")-pl.col("pos")).alias("raw_tail"))
        tails.append(d.filter((pl.col("tail") < 10)|(pl.col("raw_tail") < 10)).select("tail","raw_tail","target")
                     .group_by("tail","raw_tail").agg(pl.col("target").sum().alias("hits"),pl.len().alias("rows")))
        head = d.filter(pl.col("tail")<4).with_columns((pl.col("tail")%2 == 0).alias("edge"))
        sums = head.group_by("feed_id").agg(
            pl.col("target").filter(pl.col("tail")==k).first().alias(f"t{k}") for k in range(4))
        extras = d.group_by("feed_id").agg(pl.col("user_id","mx","n").first(),
                     pl.col("target").sum().alias("positives"), 
                     pl.col("tail").filter(pl.col("target")==1).min().alias("lastpositive_tail"),
                     pl.col("raw_tail").filter(pl.col("target")==1).min().alias("lastpositive_raw_tail"))
        feed_summaries.append(sums.join(extras,on="feed_id",validate="1:1"))
        e = head.group_by("pos","n","edge").agg(pl.col("target").sum().alias("hits"),pl.len().alias("rows"))
        exact.append(e)
        sources.append({"shard":path.name,"feeds":len(sums),"rows":len(d),
                        "paired_diff":sums.select(((pl.col("t0")+pl.col("t2")-pl.col("t1")-pl.col("t3"))*.5).mean()).item()})
    allfeeds = pl.concat(feed_summaries)
    k = pl.concat(tails).group_by("tail","raw_tail").agg(pl.col("hits","rows").sum())
    endpoint = {}
    for key in ["tail","raw_tail"]:
        t = k.filter(pl.col(key)<10).group_by(key).agg(pl.col("hits","rows").sum()).sort(key)
        endpoint[key] = t.with_columns((pl.col("hits")/pl.col("rows")).alias("ctr")).to_dicts()
    g = pl.concat(exact).group_by("pos","n","edge").agg(pl.col("hits","rows").sum())
    a = g.filter(pl.col("edge")).drop("edge")
    b = g.filter(~pl.col("edge")).drop("edge")
    joined = a.join(b,on=["pos","n"],how="inner",validate="1:1").filter((pl.col("rows")>=10)&(pl.col("rows_right")>=10))
    w = joined["rows"].to_numpy()
    treated = np.average(joined["hits"]/joined["rows"],weights=w)
    control = np.average(joined["hits_right"]/joined["rows_right"],weights=w)
    exactresult = {"cells":len(joined),"edge_rows":int(w.sum()),"fraction_all_edge": w.sum()/(2*len(allfeeds)),
                   "neighbor_rows":joined["rows_right"].sum(),"edge_ctr":treated,"standardized_1_3_ctr":control,
                   "standardized_difference":treated-control}
    y = allfeeds.select(((pl.col("t0")+pl.col("t2")-pl.col("t1")-pl.col("t3"))*.5).alias("diff"),
                        ((pl.col("t0")+pl.col("t2"))*.5).alias("edge"),
                        ((pl.col("t1")+pl.col("t3"))*.5).alias("neighbor"),"positives","n","mx","lastpositive_tail",
                        "lastpositive_raw_tail",
                        pl.when(pl.col("user_id")>0).then(pl.col("user_id").cast(pl.Int64))
                          .otherwise(-pl.col("feed_id").cast(pl.Int64)-1).alias("cluster"))
    strat = {}
    for name,v in [("feed_size",np.digitize(y["n"],[21,51,101,201])),
                   ("mx_pos", np.digitize(y["mx"],[20,50,100,200,299])),
                   ("mx_pos_parity", y["mx"].to_numpy()%2),
                   ("single_positive", y["positives"].to_numpy() == 1)]:
        strat[name] = [{"bin":int(k),"feeds":int((v==k).sum()),
                        "edge":np.asarray(y["edge"])[v==k].mean(),
                        "neighbor":np.asarray(y["neighbor"])[v==k].mean()} for k in np.unique(v)]
    # Bootstrap user clusters after summing repeated users. Chunk only 1000 independent draws for large groups.
    _, ix = np.unique(y["cluster"], return_inverse=True)
    sums = np.bincount(ix,weights=y["diff"])
    sizes = np.bincount(ix)
    rng = np.random.default_rng(6718)
    boot = []
    for _ in range(2000):
        drawn = rng.integers(0,len(sizes),len(sizes))
        boot.append(sums[drawn].sum()/sizes[drawn].sum())
    return {"shards":sources, "rows":sum(s["rows"] for s in sources),"feeds":len(y), "user_clusters":len(sums),
            "feed_size_quantiles_0_25_50_75_100":np.quantile(y["n"],[0,.25,.5,.75,1]).tolist(),
            "ctr_last_positions":endpoint,"paired_0_2_minus_1_3":{"mean":y["diff"].mean(), "ci95":np.quantile(boot,[.025,.975]).tolist()},
            "same_absolute_position_and_feed_size":exactresult,
            "terminal_positive_fraction_of_all_labels":(2*y["edge"].sum()/y["positives"].sum()),
            "prob_latest_positive_in_final_three_dense":(y["lastpositive_tail"]<3).mean(),
            "prob_latest_positive_in_final_three_raw":(y["lastpositive_raw_tail"]<3).mean(),
            "strata":strat}

def randomized_control():
    val = Path("/tmp/avito-model-plan/real_val/impressions")
    data = pl.read_parquet(sorted(val.glob("*.parquet")),columns=["feed_id","user_id","target"])
    d = data.select("feed_id","user_id",*[pl.col("target").list.get(-1-k).alias(f"t{k}") for k in range(4)])
    arr = d.select((pl.col("t0")+pl.col("t2")-pl.col("t1")-pl.col("t3"))*.5).to_series().to_numpy()
    users = d.select(pl.when(pl.col("user_id")>0).then(pl.col("user_id").cast(pl.Int64))
                     .otherwise(-pl.col("feed_id").cast(pl.Int64)-1)).to_series().to_numpy()
    return {"ctr_last_four_stored_order":[d[f"t{k}"].mean() for k in range(4)],
            "paired_0_2_minus_1_3":describe(arr,users)}

def nn_match():
    frame = pl.read_parquet("/tmp/avito-gap-prodscores.parquet").with_columns(
        percentile("nn").alias("nr"),percentile("history_cosine_max").alias("h"),
        (pl.col("pos").rank("ordinal",descending=True).over("feed_id")-1).alias("tail"))
    samples = {"near_nn":[], "near_nn_and_features":[]}
    for f in frame.partition_by("feed_id"):
        j = f["tail"].to_numpy()
        edge, other = np.isin(j,[0,2]), ~np.isin(j,[0,2])
        n = f["nr"].to_numpy()
        x = f.select(*RANKS,"h").to_numpy()
        y = f["target"].to_numpy()
        diff = y[edge,None]-y[other][None,:]
        near = np.abs(n[edge,None]-n[other][None,:])<=.05
        within = np.abs(x[edge,None,:]-x[other][None,:,:]).max(axis=2)<=.2
        u = f["user_id"][0] if f["user_id"][0]>0 else -f["feed_id"][0]-1
        for name,sel in (("near_nn",near),("near_nn_and_features",near&within)):
            if sel.any():
                samples[name].append([diff[sel].mean(),u,sel.sum()])
    results = {}
    for name, sample in samples.items():
        x=np.array(sample)
        results[name] = {**describe(x[:,0],x[:,1]), "matched_pairs":int(x[:,2].sum())}
    return results

def raw_sort():
    paths = sorted(Path("/tmp/avito-ml-cup-2026/neural-raw/train/impressions").glob("*.parquet"))
    raw = pl.read_parquet(paths,columns=["pos"])
    desc = raw.select(pl.col("pos").list.eval(pl.element().diff().lt(0)).list.any().sum()).item()
    repeats = raw.select(pl.col("pos").list.eval(pl.element().diff().eq(0)).list.any().sum()).item()
    return {"raw_local_shards":len(paths), "feeds":len(raw),"at_least_one_decreasing_step":desc,
            "at_least_one_adjacent_equal_position":repeats}

if __name__=="__main__":
    report={"production_replication":endpoint_rows(),"val_placebo":randomized_control(),"nn_matched":nn_match(),"source_order":raw_sort()}
    (OUT/"terminal.json").write_text(json.dumps(report,indent=2)+"\n")
