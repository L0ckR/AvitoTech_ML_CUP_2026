"""Forecast recurrence of a historical topic after the buyer's last visit."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.special import expit

from experiments.target_039.intent_switch.teacher import BOOK, TRAIN, VAL
from research.semantic_ids_20261118.quantize import unit, assign
from ..market.graph import embeddings
from ..organic_choices.data import CUT, H

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-episode-return")
PAST = Path("/tmp/avito-prospective-choices/earlier.parquet")
WINDOW = 96
FUTURE = 24
MARK = ["again", "type_change", "source_change", "kind1", "source1", "source0", "kind2", "kind3", "kind4"]
CAT = ["cat", "sid"]


class Codebook:
    def __init__(self, root):
        self.vec = embeddings(root)
        self.book = np.load(BOOK)["first"]
        self.cache = np.full(len(self.vec), -2, dtype=np.int8)

    def nodes(self, ix, cat):
        ix = np.asarray(ix).astype(int)
        cat = np.asarray(cat).astype(np.int32)
        valid = (ix >= 0) & (cat >= 0) & (cat < 54)
        keys = np.unique(ix[valid])
        keys = keys[self.cache[keys] == -2]
        for n in range(0, len(keys), 32768):
            s = keys[n:n+32768]
            v = unit(self.vec[s])
            self.cache[s] = np.where(v.any(1), assign(v, self.book), -1)
        node = np.full(len(ix), -1, dtype=np.int32)
        code = self.cache[ix[valid]]
        node[valid] = np.where(code >= 0, cat[valid] * 64 + code.astype(np.int32), -1)
        return node


def history(frame, book, production):
    cols = ["item", "ix", "category", "kind", "source"]
    h = (frame.select("feed_id", *[pl.col(c).list.head(WINDOW+(FUTURE if production else 0)).alias(n)
                                     for c, n in zip(H, cols)])
         .explode(cols).filter(pl.col("item").is_not_null())
         .with_columns((pl.col("feed_id").cum_count().over("feed_id")-1).cast(pl.Int32).alias("age")))
    groups = book.nodes(h["ix"], h["category"])
    h = h.with_columns(pl.Series("node", groups))
    split = FUTURE if production else 0
    # Retain actual distance in events; a missing code or ID does not join visits across a gap.
    context = h.filter((pl.col("age") >= split) & (pl.col("item") > 0) & (pl.col("node") >= 0))
    if production:
        past_ids = h.filter((pl.col("age") >= split) & (pl.col("item") > 0)).select("feed_id", "item").unique()
        fut = (h.filter((pl.col("age") < split) & (pl.col("item") > 0) & (pl.col("node") >= 0))
               .join(past_ids, on=["feed_id","item"], how="anti").sort(["feed_id","age"], descending=[False, True])
               .unique(["feed_id","item"], keep="first", maintain_order=True)
               .with_columns(pl.len().over("feed_id").alias("n_future")))
        fut = fut.filter(pl.col("n_future") >= 8).group_by("feed_id",maintain_order=True).head(8)
        context = context.join(fut.select("feed_id").unique(), on="feed_id",how="semi")
    if not len(context):
        return None
    keys = ["feed_id","node"]
    per_item = keys + ["item"]
    ctx = (context.sort("feed_id","age").with_columns((pl.col("age")-split).alias("age"))
           .with_columns(pl.col("item").shift(-1).over(per_item).is_not_null().alias("again"),
                         (pl.col("kind") != pl.col("kind").shift(-1).over(per_item)).fill_null(False).alias("type_change"),
                         (pl.col("source") != pl.col("source").shift(-1).over(per_item)).fill_null(False).alias("source_change"),
                         *[(pl.col("kind") == k).alias("kind"+str(k)) for k in [1,2,3,4]],
                         *[(pl.col("source") == s).alias("source"+str(s)) for s in [0,1]],
                         (pl.col("age").diff().over(keys).fill_null(1) != 1).alias("new_visit"),
                         pl.len().over(keys).cast(pl.Int32).alias("n"),
                         pl.len().over("feed_id").alias("history_n"),
                         pl.col("node").n_unique().over("feed_id").alias("history_topics"))
           .with_columns((pl.col("new_visit").cum_sum().over(keys)==0).alias("latest"),
                         (pl.col("age").cum_count().over(keys).cast(pl.Int32)-1).alias("index")))
    # Derange non-singleton topics deterministically; all markers of an event move together.
    offset = (pl.struct(keys).hash(seed=67647) % (pl.col("n")-1).clip(1).cast(pl.UInt64)).cast(pl.Int32)+1
    ctx = ctx.with_columns(((pl.col("index")+offset) % pl.col("n")).alias("source_index"))
    donated = ctx.select(*keys, pl.col("index").alias("source_index"), *[pl.col(m).alias(m+"_rot") for m in MARK])
    ctx = ctx.join(donated, on=keys+["source_index"], how="left", validate="1:1", maintain_order="left")
    features = [pl.col("n").first(), pl.col("history_n").first(), pl.col("history_topics").first(),
                pl.col("age").min().alias("last_age"), pl.col("age").max().alias("first_age"),
                pl.col("age").mean().alias("mean_age"), pl.col("new_visit").sum().alias("returns"),
                pl.col("item").n_unique().alias("unique_items"), pl.col("latest").sum().alias("run"),
                *[(pl.col("age") < k).sum().alias("recent"+str(k)) for k in (4,16,48)],
                *[pl.col(m).sum().alias("total_"+m) for m in MARK]]
    for suffix in ["", "_rot"]:
        for m in MARK:
            col=pl.col(m+suffix)
            features += [col.first().alias("last_"+m+suffix),
                         (col & pl.col("latest")).sum().alias("run_"+m+suffix)]
    out = (ctx.group_by(keys,maintain_order=True).agg(features)
           .with_columns((pl.col("node")//64).alias("cat"), (pl.col("node")%64).alias("sid"))
           .join(frame.select("feed_id","timestamp"), on="feed_id", validate="m:1"))
    if production:
        labels=fut.select(*keys).unique().with_columns(pl.lit(True).alias("label"))
        out=out.join(labels,on=keys,how="left").with_columns(pl.col("label").fill_null(False))
    return out


def materialize(source):
    production = source == "source"
    book=Codebook(TRAIN if production else VAL)
    path=str(PAST) if production else str(VAL/"impressions/*.parquet")
    cols=["feed_id","timestamp",*H]
    if not production:
        cols += ["item_id","category_id","item_id__embedding_idx"]
    df=pl.read_parquet(path,columns=cols)
    output=[]; candidates=[]
    for index, part in enumerate(df.iter_slices(1536)):
        x=history(part,book,production)
        if x is not None:
            output.append(x)
        if not production:
            c=part.select("feed_id",*cols[-3:]).explode(cols[-3:])
            node=book.nodes(c["item_id__embedding_idx"],c["category_id"])
            candidates.append(c.select("feed_id","item_id").with_columns(pl.Series("node",node)))
        if index%32 == 0:
            print(source,"batches",index,flush=True)
    pl.concat(output).write_parquet(WORK/(source+".parquet"))
    if candidates:
        pl.concat(candidates).write_parquet(WORK/"candidates.parquet")


def paired_head(w):
    # One pair per buyer with same category, coarse age and occurrence count.
    rows=(w.with_columns((pl.col("last_age")//8).alias("age_bin"),
                          (pl.col("n").clip(1,8)).alias("count_bin"),
                          pl.col("node").hash(63251).alias("order")).sort("order"))
    keys=["feed_id","cat","age_bin","count_bin"]
    pos=rows.filter(pl.col("label")).unique(keys,keep="first",maintain_order=True)
    neg=rows.filter(~pl.col("label")).unique(keys,keep="first",maintain_order=True)
    p=pos.join(neg,on=keys,suffix="_negative").sort("order").unique("feed_id",keep="first")
    out={"buyers":len(p)}
    for name in ["base","real","rotate"]:
        d=p[name].to_numpy()-p[name+"_negative"].to_numpy()
        out[name]=float(np.mean((d>0)+.5*(d==0))) if len(d) else None
    return out


def fit():
    df=pl.read_parquet(WORK/"source.parquet")
    val=pl.read_parquet(WORK/"val.parquet")
    base=CAT+["n","history_n","history_topics","last_age","first_age","mean_age","returns","unique_items","run",
              "recent4","recent16","recent48"]+["total_"+m for m in MARK]
    extra=[k+m for m in MARK for k in ["last_","run_"]]
    variants={"base":base,"real":base+extra,"rotate":base+[n+"_rot" for n in extra]}
    fit=df["timestamp"].to_numpy()<CUT
    weight=1./df.select(pl.len().over("feed_id")).to_series().to_numpy()
    y=df["label"].to_numpy().astype(float)
    hold=df.filter(~pl.Series(fit))
    predictions=val.select("feed_id","node")
    stats={}
    for name, features in variants.items():
        x=df.select(features).to_numpy().astype("f4")
        params=dict(objective="binary",num_leaves=24,max_bin=127,min_data_in_leaf=200,
                    learning_rate=.07,lambda_l2=10,num_threads=4,force_col_wise=True,verbosity=-1,seed=2291,deterministic=True)
        model=lgb.train(params,lgb.Dataset(x[fit],y[fit],weight=weight[fit]/weight[fit].mean(),
                            categorical_feature=[0,1]),num_boost_round=110)
        prob=model.predict(x[~fit],raw_score=True,num_threads=4)
        stats[name]={"log_loss":float(np.average(np.logaddexp(0,prob)-y[~fit]*prob,weights=weight[~fit])),
                      "brier":float(np.average((expit(prob)-y[~fit])**2,weights=weight[~fit]))}
        model.save_model(WORK/(name+".txt"))
        hold=hold.with_columns(pl.Series(name,prob))
        predictions=predictions.with_columns(pl.Series("prob_"+name,model.predict(val.select(features).to_numpy().astype("f4"),
                                                raw_score=True,num_threads=4)))
    candidates=pl.read_parquet(WORK/"candidates.parquet").join(predictions,on=["feed_id","node"],how="left",validate="m:1")
    candidates=(candidates.with_columns(pl.col("prob_real").is_not_null().alias("covered"))
                .with_columns(pl.col("prob_base","prob_real","prob_rotate").fill_null(0)).rename({"node":"group_node"}))
    assert len(candidates)==1389971 and not candidates.select("feed_id","item_id").is_duplicated().any()
    candidates.write_parquet(WORK/"ranking.partial.parquet")
    (WORK/"ranking.partial.parquet").replace(WORK/"ranking.parquet")
    stats.update(fit_buyers=df.filter(pl.Series(fit))["feed_id"].n_unique(),held_buyers=hold["feed_id"].n_unique(),
                 fit_topics=int(fit.sum()),held_topics=len(hold),source_pair=paired_head(hold),covered=float(candidates["covered"].mean()))
    (HERE/"training.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(stats,flush=True)


if __name__=="__main__":
    WORK.mkdir(exist_ok=True)
    for stage in ["source","val"]:
        if not (WORK/(stage+".parquet")).exists():
            materialize(stage)
    fit()
