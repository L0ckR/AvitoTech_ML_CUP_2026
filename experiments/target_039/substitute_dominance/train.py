"""Screen pairwise numeric advantages over semantic substitutes on early OOF feeds."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest, ordinal, paired_bootstrap, per_feed_ndcg
from experiments.target_039.intent_switch.train import baseline_features, fit_loss
from experiments.target_039.learner.fit import OOF
from experiments.target_039.old_interest_tenth.features import CANDIDATES

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-substitute-dominance")
KEYS = ["feed_id","item_id"]
NUM = [f"f{i}" for i in range(1,6)]
RANK = [f"{name}_feed_rank" for name in NUM]
SINGLE = [group+"_single_"+col for group in ("true","placebo") for col in NUM]
PAIRS = [f"{a}_{b}_{code}" for a,b in itertools.combinations(NUM,2) for code in ("pp","pm","mp","mm")]
ARMS = ("common","true","placebo")
RULE = ("Require positive pooled OOF full-list NDCG gains vs r02, common, and placebo, "
        "and true strictly above placebo in at least two of three fit-only user folds.")


def rows(split):
    condition = pl.col("wave")==0 if split=="fit" else pl.col("wave")>0
    base = (pl.scan_parquet(CANDIDATES).filter(condition)
            .select(*KEYS,"wave","feed_size","rank","user_id","target",*NUM,*RANK).collect())
    feats = pl.read_parquet(WORK / (split+".parquet")).with_columns(pl.col(KEYS).cast(pl.Int64))
    if len(feats)!=len(base):
        raise ValueError("Unmatched feature row counts")
    data = base.join(feats,on=KEYS,how="left",validate="1:1").sort(KEYS)
    if data.null_count().to_numpy().any():
        raise ValueError("Incomplete feature or label join")
    if split=="fit":
        folds = pl.read_parquet(OOF/"folds.parquet").select(pl.col("feed_id").cast(pl.Int64),"fold","user_group")
        data = data.join(folds,on="feed_id",how="left",validate="m:1",maintain_order="left")
        if data["fold"].null_count() or data.group_by("user_group").agg(pl.col("fold").n_unique())["fold"].max()!=1:
            raise ValueError("Broken OOF separation")
        if len(data)!=726714 or data["feed_id"].n_unique()!=7533 or not data["target"].is_in([0,1]).all():
            raise ValueError("Unexpected fit roster/targets")
    elif len(data)!=662210 or data["feed_id"].n_unique()!=6880 or not (data["target"]==-1).all():
        raise ValueError("Held data must be complete and blinded")
    return data


def design(frame):
    k = frame["neighbor_count"].to_numpy().astype(float)
    single = frame.select(SINGLE).to_numpy().astype(float)
    if (single<0).any() or (single>2*k[:,None]).any():
        raise ValueError("Illegal marginal counts")
    common = np.column_stack([frame.select(NUM+RANK).to_numpy(),np.log1p(k),
                              (.5*single+.5)/(k[:,None]+1.)])
    heads = {"common":common}
    for arm in ("true","placebo"):
        d = frame.select([arm+"_dom_"+p for p in PAIRS]).to_numpy().astype(float)
        if (d<0).any() or (d>k[:,None]).any():
            raise ValueError("Illegal joint counts")
        heads[arm] = np.column_stack([common,(d+.25)/(k[:,None]+1.)])
    return heads


def predict(train,test):
    tr = baseline_features(train)
    anchor = fit_loss(tr,np.zeros(len(tr)),train,.0001,[(1.e-6,None)]*tr.shape[1])
    offset = tr @ anchor
    base = baseline_features(test) @ anchor
    x, z = design(train), design(test)
    scores = {}
    for arm in ARMS:
        center, scale = x[arm].mean(0),x[arm].std(0).clip(min=.10)
        features = ((x.pop(arm)-center)/scale).clip(-6.,6.)
        coef = fit_loss(features,offset,train,.01)
        scores[arm] = base+((z.pop(arm)-center)/scale).clip(-6.,6.) @ coef
        if not np.isfinite(scores[arm]).all():
            raise ValueError("Nonfinite scores")
    return scores


def summarize(frame, oof):
    feed,item,y,rank = (frame[col].to_numpy() for col in [*KEYS,"target","rank"])
    feed_ids,idx = np.unique(feed,return_index=True)
    fold = frame["fold"].to_numpy()[idx]
    group = frame["user_group"].to_numpy()[idx]
    def ndcg(scores):
        ids,values = per_feed_ndcg(feed,y,scores)
        np.testing.assert_array_equal(feed_ids,ids)
        return values
    values = {"r02":ndcg(-rank.astype(float))}
    for arm,score in oof.items():
        values[arm] = ndcg(ordinal(feed,item,score))
    contrasts = {}
    for arm in ("r02","common","placebo"):
        delta = values["true"]-values[arm]
        delta[np.abs(delta)<1.e-14] = 0.
        summary = paired_bootstrap(delta,group)
        summary["by_fold"] = [float(delta[fold==k].mean()) for k in (0,1,2)]
        contrasts[arm] = summary
    promote = (all(item["delta_ndcg"]>0 for item in contrasts.values()) and
               sum(d>0 for d in contrasts["placebo"]["by_fold"])>=2)
    per = pl.DataFrame({"feed_id":feed_ids,"fold":fold,"user_group":group,**values})
    per.write_parquet(HERE/"fit_per_feed.parquet",compression="zstd")
    return {"fit_feeds":len(feed_ids),"fit_rows":len(feed),"fit_positives":int(y.sum()),
            "fit_ndcg":{k:float(v.mean()) for k,v in values.items()},"contrasts_true_vs":contrasts,
            "fit_per_feed_sha256":digest(HERE/"fit_per_feed.parquet"),"screening_rule":RULE,"promote":bool(promote),
            "features": {"common":NUM+RANK+["log1p_neighbor_count"]+SINGLE,
                         "joint":PAIRS,"smoothing":"single (wins including half ties + .5)/(k+1); joint (wins+.25)/(k+1)"},
            "ridge":.01,"fit_rows_sha256":digest(WORK/"fit.parquet"),"candidates_sha256":digest(CANDIDATES),
            "folds_sha256":digest(OOF/"folds.parquet")}


def screen(frame):
    oof = {k:np.full(len(frame),np.nan) for k in ARMS}
    fold = frame["fold"].to_numpy()
    for k in (0,1,2):
        test = fold==k
        scores = predict(frame.filter(~test),frame.filter(test))
        for arm,score in scores.items():
            oof[arm][test] = score
        print("Completed fit fold",k,flush=True)
    if any(not np.isfinite(s).all() for s in oof.values()):
        raise ValueError("Incomplete OOF predictions")
    prediction_path = WORK/"fit_predictions.parquet"
    out = frame.select(*KEYS,"fold",pl.col("rank").alias("r02_rank")).with_columns(
        *(pl.Series(arm,score) for arm,score in oof.items()))
    partial = prediction_path.with_suffix(".partial")
    out.write_parquet(partial,compression="zstd")
    partial.replace(prediction_path)
    report = summarize(frame,oof)
    report["oof_predictions_sha256"] = digest(prediction_path)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=["fit","held"],default="fit")
    args=parser.parse_args()
    if args.split=="fit":
        result=screen(rows("fit"))
        (HERE/"fit_results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        print(json.dumps(result["contrasts_true_vs"]),result["promote"],flush=True)
        return
    result=json.loads((HERE/"fit_results.json").read_text())
    if not result["promote"] or result["fit_rows_sha256"] != digest(WORK/"fit.parquet"):
        raise ValueError("Stage A did not qualify for held scoring")
    frame=rows("held")
    pred=predict(rows("fit"),frame)
    frame.select(*KEYS,pl.col("rank").alias("r02_rank")).with_columns(
        *(pl.Series(arm,scores) for arm,scores in pred.items())).write_parquet(WORK/"predictions.parquet",compression="zstd")


if __name__=="__main__":
    main()
