"""Reproduce the fixed temporal exposure and date-permutation study from repo root."""
import hashlib
import json
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import polars as pl

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT.parent))
from compare_substitutes import midrank, sign_p
from experiments.neural_fulltrain_20261117.compare import paired_bootstrap, per_feed_ndcg, ordinal

BASE = ROOT / "solution/history-neural-fulltrain-r02/ensemble-validation.parquet"
CACHE = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features")
KEYS = ["feed_id","item_id"]
CLOSE = int(datetime.fromisoformat("2026-09-20T00:00:00+03:00").timestamp())
DAY = 86400
BINS = [(3,5,"3–4"),(5,10,"5–9"),(10,2**31,"10+")]


def historical(protocol):
    collected = []
    counts = {"source_rows":0,"rows_at_or_after_close":0,"window_rows":0,"unknown_item_rows":0}
    feed_ids = []
    for name in protocol["shards"]:
        path = CACHE / "train" / name
        d = pl.read_parquet(path, columns=["feed_id","item_id","pos","timestamp","category_id"])
        counts["source_rows"] += len(d)
        counts["rows_at_or_after_close"] += (d["timestamp"]>=CLOSE).sum()
        d = d.filter(pl.col("timestamp").is_between(CLOSE-7*DAY,CLOSE,closed="left"))
        counts["window_rows"] += len(d)
        counts["unknown_item_rows"] += (d["item_id"]<=0).sum()
        d = d.filter(pl.col("item_id")>0).sort("pos").unique(KEYS,keep="first")
        feed_ids.append(d["feed_id"].unique().to_numpy())
        collected.append(d)
    ids = np.concatenate(feed_ids)
    assert len(np.unique(ids))==len(ids)
    d = pl.concat(collected)
    counts["unique_feed_items"] = len(d)
    counts["unique_feeds"] = len(ids)
    counts["duplicate_known_feed_items_dropped"] = counts["window_rows"]-counts["unknown_item_rows"]-len(d)
    posbin = np.searchsorted([0,2,4,9,19,39,79,159], d["pos"].to_numpy(), side="left")
    d = d.with_columns(pl.Series("bin",posbin.astype(np.uint8))).sort("category_id","bin","feed_id","item_id")
    del collected
    cat = d["category_id"].to_numpy().astype(np.int16)
    timestamp = d["timestamp"].to_numpy()
    recent = timestamp>=CLOSE-2*DAY
    counts["recent_unique_feed_items"] = int(recent.sum())
    strata = cat*9+d["bin"].to_numpy()
    starts = np.r_[0,np.flatnonzero(strata[1:]!=strata[:-1])+1,len(d)]
    rng = np.random.default_rng(73)
    fake_timestamp = timestamp.copy()
    for start,end in zip(starts[:-1],starts[1:]):
        rng.shuffle(fake_timestamp[start:end])
    fake = fake_timestamp>=CLOSE-2*DAY
    assert np.array_equal(np.add.reduceat(recent.astype(np.int64),starts[:-1]),
                          np.add.reduceat(fake.astype(np.int64),starts[:-1]))
    counts["permutation_strata"] = len(starts)-1
    counts["fraction_recent_indicator_changed_by_shuffle"] = float(np.mean(fake!=recent))
    cn = np.bincount(cat,minlength=128)
    cr = np.bincount(cat,weights=recent,minlength=128)
    cat_share = np.divide(cr,cn,out=np.zeros_like(cr),where=cn>0)
    unique,ix = np.unique(d["item_id"].to_numpy(),return_inverse=True)
    n = np.bincount(ix)
    r = np.bincount(ix,weights=recent).astype(np.int32)
    placebo = np.bincount(ix,weights=fake).astype(np.int32)
    assert np.array_equal([n.sum(),r.sum(),placebo.sum()],[len(d),int(recent.sum()),int(recent.sum())])
    counts["unique_items"] = len(n)
    counts["items_eligible"] = int((n>=3).sum())
    return (pl.DataFrame({"item_id":unique,"n":n.astype(np.int32),"recent":r,"shuffle_recent":placebo}),
            cat_share,counts)


def index(d,table,cs):
    d = d.join(table,on="item_id",how="left",validate="m:1",maintain_order="left").with_columns(
        pl.col("n","recent","shuffle_recent").fill_null(0))
    n = d["n"].to_numpy()
    exp = cs[d["category_id"].to_numpy()] * n
    return d.with_columns(*[pl.Series(name,np.where(n>=3,(d[k].to_numpy()-exp)/(n+10),0.0))
                            for name,k in [("excess","recent"),("placebo_excess","shuffle_recent")]])


def coverage(d):
    n = d["n"].to_numpy()
    e = n>=3
    out = {"rows":len(d),"eligible_rows":int(e.sum()),"eligible_share":float(e.mean()),
           "feeds":d["feed_id"].n_unique(),"feed_coverage":d.filter(pl.col("n")>=3)["feed_id"].n_unique()/d["feed_id"].n_unique(),
           "min_gap_days":(d["timestamp"].min()-CLOSE)/DAY,"max_gap_days":(d["timestamp"].max()-CLOSE)/DAY,
           "count_bins":{}}
    if "target" in d:
        y = d["target"].to_numpy()
        out["positive_share_covered"] = float(np.dot(e.astype(np.int64),y)/y.sum())
    for lo,hi,name in BINS:
        s = (n>=lo)&(n<hi)
        part = {"candidate_share":float(s.mean()),"rows":int(s.sum())}
        if "target" in d:
            part["positive_share"] = float(y[s].sum()/y.sum())
        out["count_bins"][name] = part
    return out


def prior_checks(d):
    d = d.filter(pl.col("n")>=3)
    released = pl.read_parquet(ROOT/"solution/item_priors.parquet")
    expanded = pl.read_parquet(ROOT/"research/prior_expansion_20261117/candidate_item_priors64.parquet",
                              columns=["item_id","views64","engagement64"])
    d = d.join(released,on="item_id",how="left",validate="m:1").join(expanded,on="item_id",how="left",validate="m:1")
    d = d.with_columns(pl.col("item_log_views","item_log_history_users").fill_null(0),
                       pl.col("item_engagement").fill_null(1))
    assert d["views64"].null_count()==0
    return {"released_prior_nonzero_views_share":(d["item_log_views"]>0).mean(),
            "correlations_over_eligible_candidate_rows":{
                col:d.select(pl.corr("excess",col,method="spearman")).item()
                for col in ("score","n","item_log_views","item_engagement","item_log_history_users","views64","engagement64")}}


def score(d):
    feed,item,y,base,n = (d[c].to_numpy() for c in ("feed_id","item_id","target","score","n"))
    ids,starts,sizes = np.unique(feed,return_index=True,return_counts=True)
    ref = (base.astype(np.float64)-.5)/np.repeat(sizes,sizes)
    ord_base = ordinal(feed,item,ref)
    assert np.array_equal(ord_base,base)
    signal = {}
    for col in ("excess","placebo_excess"):
        z = d[col].to_numpy()
        sig = np.zeros(len(d),dtype=np.float64)
        for start,size in zip(starts,sizes):
            sl = slice(start,start+size)
            sig[sl] = midrank(z[sl],n[sl]>=3)
        signal[col] = sig
    per = d.select("feed_id","timestamp","user_id","tuning").unique().sort("feed_id")
    np.testing.assert_array_equal(ids,per["feed_id"])
    per = per.with_columns(pl.when(pl.col("user_id")>0).then(pl.col("user_id").cast(pl.Int64))
                           .otherwise(-pl.col("feed_id").cast(pl.Int64)-1).alias("cluster"))
    _,ndcg = per_feed_ndcg(feed,y,base)
    per = per.with_columns(pl.Series("base",ndcg))
    for name,change in signal.items():
        for lim,mask in [("all",np.ones(len(n),dtype=bool)),*[(nm,(n>=lo)&(n<hi)) for lo,hi,nm in BINS]]:
            v = ref + .05*change*mask
            # Break exact blend ties with the original unique rank, then emit float32 ranks.
            ranks = np.empty(len(n),dtype=np.float32)
            order = np.lexsort((-ref,-v,feed))
            ranks[order] = np.repeat(sizes,sizes)-(np.arange(len(n))-np.repeat(starts,sizes))
            _,ndcg = per_feed_ndcg(feed,y,ranks)
            per = per.with_columns(pl.Series(f"{name}_{lim}",ndcg))
    return per


def fit_stats(per,d):
    out,all_p = {},[]
    for name,flg,ct in [("tune",True,2069),("late",False,4811)]:
        p = per.filter(pl.col("tuning")==flg)
        s = d.filter(pl.col("tuning")==flg)
        assert len(p)==ct
        report={"coverage":coverage(s),"ndcg":{col:p[col].mean() for col in ["base","excess_all","placebo_excess_all"]},
                "differences":{},"frequency_ablation":{}}
        cl = p["cluster"].to_numpy()
        for control in ["base","placebo_excess_all"]:
            delta = (p["excess_all"]-p[control]).to_numpy()
            sm = paired_bootstrap(delta,cl)
            sm["p_positive"] = sign_p(delta,cl)
            all_p.append(sm["p_positive"])
            report["differences"][control] = sm
        for _,_,b in BINS:
            report["frequency_ablation"][b]={
                control:paired_bootstrap((p[f"excess_{b}"]-p[control]).to_numpy(),cl)
                for control in ("base",f"placebo_excess_{b}")}
        out[name] = report
    return out,all_p


if __name__=="__main__":
    protocol = json.loads((OUT/"protocol.json").read_text())
    table, category, counts = historical(protocol)
    cols=["feed_id","item_id","category_id","timestamp"]
    val = pl.read_parquet(sorted((CACHE/"val").glob("*.parquet")),columns=[*cols,"user_id","target"])
    main = pl.read_parquet(BASE)
    d = main.join(val.rename({"target":"raw_target"}),on=KEYS,how="left",validate="1:1").sort(KEYS)
    assert (len(d)==662210 and not d["timestamp"].null_count() and d["target"].equals(d["raw_target"])
            and (d["timestamp"]>1790110848).all() and d["tuning"].equals(d["timestamp"]<=1790233728))
    d = index(d,table,category)
    test = pl.read_parquet(sorted((CACHE/"test").glob("*.parquet")),columns=cols)
    assert len(test)==2904806 and test["feed_id"].n_unique()==28595 and test["timestamp"].min()>d["timestamp"].max()
    test_coverage = coverage(index(test,table,category))
    per=score(d)
    splits,ps=fit_stats(per,d)
    result={"protocol_sha256":hashlib.sha256((OUT/"protocol.json").read_bytes()).hexdigest(),
            "code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "base_sha256":hashlib.sha256(BASE.read_bytes()).hexdigest(),
            "freeze_epoch_exclusive":CLOSE,"history":counts,"splits":splits,"test_coverage":test_coverage,
            "prior_overlap":prior_checks(d),"joint_replication_p_unadjusted":max(ps),
            "bonferroni_upper_bound_three":min(1,3*max(ps))}
    (OUT/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
