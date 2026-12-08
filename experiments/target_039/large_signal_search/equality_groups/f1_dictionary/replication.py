"""Re-test exact interior f1 equality for repeated listing pairs across buyers and dates."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from ...market.graph import ROSTER, RAW_VAL, RAW_TRAIN, embeddings
from ..local_fields.features import BOUNDS

HERE=Path(__file__).resolve().parent
WORK=Path("/tmp/avito-f1-dictionary")
CUT=1789430400
LO,HI=BOUNDS["f1"]
KEYS=["item_id","item_id2"]


def interior(n):
    return pl.col(n).is_between(LO,HI,closed="none")


def get_sample():
    WORK.mkdir(exist_ok=True)
    source=json.loads(ROSTER.read_text())
    val=pl.read_parquet(str(RAW_VAL/"impressions/*.parquet"),columns=["user_id"])
    users=val["user_id"].filter(val["user_id"]>0).unique()
    keep=["item_id","category_id","f1","f2","item_id__embedding_idx"]
    items=[];chance=[]
    for path in source.values():
        frame=(pl.read_parquet(path,columns=["feed_id","user_id","timestamp",*keep])
               .filter((pl.col("user_id")>0)&~pl.col("user_id").is_in(users.implode()))
               .with_columns(pl.col("item_id").list.len().alias("n")).explode(keep)
               .filter(pl.col("item_id")>0))
        sample=(frame.filter(pl.col("item_id").hash(seed=140331)%16==0)
                .with_columns(pl.col("f1").n_unique().over("feed_id","item_id").alias("k"))
                .filter(pl.col("k")==1).drop("k").unique(["feed_id","item_id"]))
        items.append(sample)
        chance.append(frame.filter((pl.col("timestamp")>=CUT)&interior("f1"))
                      .unique(["feed_id","item_id"]).group_by("feed_id","category_id","f1").len()
                      .group_by("feed_id","category_id").agg(pl.col("len").sum().alias("cnt"),
                              (pl.col("len")*(pl.col("len")-1)).sum().alias("num")))
    pl.concat(items).write_parquet(WORK/"sample.parquet")
    pl.concat(chance).write_parquet(WORK/"chance.parquet")


def get_pairs(frame):
    keys=["item_id","f1","f2","category_id","item_id__embedding_idx"]
    right=frame.select("feed_id",*[pl.col(k).alias(k+"2") for k in keys])
    return frame.join(right,on="feed_id").filter(pl.col("item_id")<pl.col("item_id2"))


def recurrent():
    d=pl.read_parquet(WORK/"sample.parquet")
    # Partition pair joins on the first ID to bound memory in wide slates.
    chunks=[]
    for partition in range(8):
        small=d.filter((pl.col("item_id").hash(seed=78)%8)==partition)
        old=small.filter(pl.col("timestamp")<CUT)
        later=small.filter(pl.col("timestamp")>=CUT)
        def pairs(left,right):
            return left.join(right.select("feed_id",*[pl.col(k).alias(k+"2") for k in ("item_id","f1","f2","category_id","item_id__embedding_idx")]),on="feed_id").filter(pl.col("item_id")<pl.col("item_id2"))
        source=(pairs(old,d.filter(pl.col("timestamp")<CUT)).sort("timestamp","feed_id")
                .unique(KEYS,keep="first",maintain_order=True)
                .select(*KEYS,"f1","f12","f2","f22","item_id__embedding_idx","item_id__embedding_idx2","category_id","category_id2",
                        pl.col("user_id").alias("source_user"),pl.col("feed_id").alias("source_feed"),pl.col("n").alias("source_size")))
        test=(pairs(later,d.filter(pl.col("timestamp")>=CUT)).select(*KEYS,"timestamp","feed_id","user_id","n",pl.col("f1").alias("x"),
                        pl.col("f12").alias("y"),pl.col("f2").alias("a"),pl.col("f22").alias("b"))
              .join(source,on=KEYS).filter(pl.col("user_id")!=pl.col("source_user")).sort("timestamp","feed_id")
              .unique(KEYS,keep="first",maintain_order=True))
        chunks.append(test)
    data=pl.concat(chunks)
    ix=data["item_id__embedding_idx"].to_numpy()
    jx=data["item_id__embedding_idx2"].to_numpy()
    matrix=embeddings(RAW_TRAIN)
    a=matrix[ix.clip(0)].astype(float); b=matrix[jx.clip(0)].astype(float)
    sim=np.sum(a*b,axis=1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)).clip(1)
    sim[(ix<0)|(jx<0)]=np.nan
    chance=pl.read_parquet(WORK/"chance.parquet")
    d=(data.with_columns(pl.Series("sim",sim)).join(chance,on=["feed_id","category_id"],how="left")
       .with_columns((pl.col("num").cast(pl.Float64)/(pl.col("cnt")*(pl.col("cnt")-1))).alias("expected"),
                     (pl.col("category_id")==pl.col("category_id2")).alias("same_category"),
                     (pl.col("f1")==pl.col("f12")).alias("old_equal"),(pl.col("x")==pl.col("y")).alias("replicated"),
                     (interior("x") & interior("y")).alias("later_interior"),(interior("f1") & interior("f12")).alias("old_interior"),
                     ((pl.col("x")!=pl.col("f1"))&(pl.col("y")!=pl.col("f12"))).alias("both_changed"),
                     (pl.col("f2")==pl.col("f22")).alias("same_f2"),(pl.col("a")==pl.col("b")).alias("later_same_f2")))
    d.write_parquet(WORK/"pairs.parquet")


def metrics(d):
    return dict(pairs=len(d),source_feeds=d["source_feed"].n_unique(),held_feeds=d["feed_id"].n_unique(),
                held_equal=d["replicated"].sum(),held_rate=d["replicated"].mean(),mean_semantic_cosine=np.nanmean(d["sim"]) if len(d) else None,
                same_f2_rate=d["same_f2"].mean(),later_same_f2_rate=d["later_same_f2"].mean(),
                chance_in_held_feed_category=d["expected"].filter(d["expected"].is_finite()).mean() if len(d) and d["same_category"].all() else None)


def main():
    if not (WORK/"chance.parquet").exists(): get_sample()
    if not (WORK/"pairs.parquet").exists(): recurrent()
    d=pl.read_parquet(WORK/"pairs.parquet")
    mask=pl.col("old_interior")&pl.col("later_interior")&pl.col("both_changed")&pl.col("same_category")
    m=d.filter(mask)
    out={"cutoff_utc":CUT,"all_repeated_distinct_old_later_buyer_pairs":len(d),"target_labels_used":False,
         "sampled_eligible_feeds":pl.scan_parquet(WORK/"sample.parquet").select(pl.col("feed_id").n_unique()).collect().item(),
         "groups":{}}
    for a,expr in [("initial_equal",pl.col("old_equal")),("initial_unequal",~pl.col("old_equal")),
                   ("equal_despite_different_f2",pl.col("old_equal")&~pl.col("same_f2")),
                   ("unequal_different_f2",~pl.col("old_equal")&~pl.col("same_f2")),
                   ("numeric_neighbors",~pl.col("old_equal")&((pl.col("f1")-pl.col("f12")).abs()<.002)),
                   ("same_f2",pl.col("same_f2")),("similar_vectors",pl.col("sim")>.85)]:
        out["groups"][a]=metrics(m.filter(expr))
    out["initial_equal_including_boundaries"]=metrics(d.filter(pl.col("old_equal")&pl.col("same_category")))
    mixed=d.filter((~pl.col("old_interior"))&pl.col("old_equal")&pl.col("same_category"))
    out["initial_at_boundary_and_equal"]=dict(pairs=len(mixed),later_both_interior=mixed["later_interior"].sum(),
             equality_when_later_both_interior=mixed.filter(pl.col("later_interior"))["replicated"].mean())
    out["old_interior_equal"]=dict(pairs=len(z:=d.filter(pl.col("old_interior")&pl.col("old_equal"))),
        same_category=z["same_category"].mean(),later_both_interior=z["later_interior"].mean(),
        different_values_both=z.filter(pl.col("later_interior"))["both_changed"].mean())
    # Conditional comparison against unequal pairs of equally similar products in the same category.
    strata=["category_id","sim_bin","old_f2","size_old","size_late"]
    z=m.filter(pl.col("sim").is_finite()).with_columns((pl.col("sim")*10).floor().cast(pl.Int8).alias("sim_bin"),
        pl.col("same_f2").alias("old_f2"),(pl.col("source_size")//50).clip(0,5).alias("size_old"),
        (pl.col("n")//50).clip(0,5).alias("size_late"))
    arms=[]
    for lab in [True,False]:
        label=str(int(lab))
        arms.append(z.filter(pl.col("old_equal")==lab).group_by(strata).agg(pl.len().alias("n"+label),pl.col("replicated").mean().alias("p"+label)))
    ab=arms[0].join(arms[1],on=strata)
    w=np.minimum(ab["n0"].to_numpy(),ab["n1"].to_numpy())
    out["matched"]={"strata":len(ab),"pairs_each_arm":int(w.sum()),"replication_after_equality":float(np.average(ab["p1"],weights=w)),
                    "replication_after_inequality":float(np.average(ab["p0"],weights=w))} if w.sum() else {}
    (HERE/"replication.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(json.dumps(out,indent=2),flush=True)


if __name__=="__main__":main()
