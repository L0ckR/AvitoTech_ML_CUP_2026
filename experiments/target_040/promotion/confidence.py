"""Predict the gain of replacing a whole slate from agreement of the two scoring models."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from evaluate import write_submission
from neural_prepare import write_json
from .. import validation
from ..full_graph import pool
from ..swing.measure import ndcg, offsets
from ..swing.replacement import INCUMBENT, PUBLIC


RAW = Path(".cache/target040/raw/competition")
FEATURES = ["log_size", "log_history", "anonymous", "winner_probability", "winner_margin", "top3_mass",
            "production_winner_percentile", "production_first_matches", "production_top3_overlap",
            "tree_vs_production_rank_distance", "winner_margin_times_disagreement"]
ARMS = {"slate":3, "confidence":len(FEATURES)}
RIDGE = 500.


def read(split, args):
    labels = ["target"] if split == "val" else []
    frame = pl.read_parquet(sorted((RAW/split/"impressions").glob("part-*.parquet")),
                            columns=["feed_id","user_id","timestamp","history__item_id","item_id",*labels])
    frame = frame.with_columns(pl.col("history__item_id").list.len().fill_null(0).alias("H")).drop("history__item_id")
    frame = frame.explode(["item_id",*labels]).sort(pool.KEYS)
    challenger = args.tree/f"selected-{split}.parquet"
    frame = pool.join_exact(frame, challenger, "score", "challenger")
    r02 = args.r02/f"r02-{split}.parquet"
    frame = pool.join_exact(frame, r02, "score", "production")
    f = frame["feed_id"].to_numpy()
    start,n = offsets(f)
    if (len(start),len(f)) != {"val":(14423,1389971), "test":(28595,2904806)}[split]:
        raise ValueError("Missing official slates")
    score, proxy = [frame[k].to_numpy().astype("f8") for k in ("challenger","production")]
    x = np.empty((len(start), len(FEATURES)), "f8")
    x[:,:3] = np.column_stack([np.log(n),np.log1p(frame["H"].to_numpy()[start]),frame["user_id"].to_numpy()[start]==0])
    for k,(lo,m) in enumerate(zip(start,n,strict=True)):
        a,b = score[lo:lo+m],proxy[lo:lo+m]
        ia,ib = [np.argsort(-s, kind="stable") for s in (a,b)]
        pa,pb = [np.argsort(idx) for idx in (ia,ib)]
        prob = np.exp(a[ia]-a[ia[0]])
        prob /= prob.sum()
        margin = prob[0] - (prob[1] if m>1 else 0.)
        disagree = pb[ia[0]] / max(m-1, 1)
        top = min(3, m)
        x[k,3:] = [prob[0], margin, prob[:top].sum(), disagree, ia[0]==ib[0],
                   np.isin(ia[:top],ib[:top]).mean(), np.abs(pa-pb).mean()/max(m-1,1), margin*disagree]
    if not np.isfinite(x).all():
        raise ValueError("Invalid slate confidence")
    return frame,start,x


def ridge(x, target):
    mu = x.mean(0)
    std = x.std(0).clip(1e-5)
    design = ((x-mu)/std).clip(-4,4)
    centre = design.mean(0)
    design -= centre
    beta = np.linalg.solve(design.T@design + RIDGE*np.eye(x.shape[1]), design.T@(target-target.mean()))
    return dict(mean=mu.tolist(),std=std.tolist(),centre=centre.tolist(),coef=beta.tolist(),intercept=float(target.mean()))


def vote(x, arm, models):
    if arm in ("incumbent", "challenger"):
        return np.full(len(x), arm=="challenger")
    model = models[arm]
    norm = ((x[:,:ARMS[arm]]-model["mean"])/model["std"]).clip(-4,4)-model["centre"]
    return model["intercept"] + norm@model["coef"] > 0.


def fit(args):
    frame,start,x = read("val",args)
    f,y = [frame[k].to_numpy() for k in ("feed_id","target")]
    feeds,owners,t = [frame[k].to_numpy()[start] for k in ("feed_id","user_id","timestamp")]
    ref = pl.DataFrame(dict(feed_id=feeds)).join(
        pl.read_parquet(validation.ARCHIVE, columns=["feed_id","mean512","issued_swa512"]), on="feed_id",
        how="left", validate="1:1",maintain_order="left")
    later = t>validation.FIT_END
    train = ~later & ~np.isin(owners,np.unique(owners[later & (owners>0)]))
    if train.sum()!=7533:
        raise ValueError("Invalid router training population")
    candidate = ndcg(f,y,frame["challenger"].to_numpy())
    baseline = np.where(later,ref["issued_swa512"].to_numpy(),ref["mean512"].to_numpy())
    delta = candidate-baseline
    if not np.isfinite(delta).all():
        raise ValueError("Missing aligned per-feed reference")
    fold = np.where(owners>0, owners.astype("i8"), -feeds.astype("i8")-1) % 4
    rules = ("incumbent", *ARMS, "challenger")
    oof = {k:np.zeros(len(feeds),bool) for k in rules}
    for k in range(4):
        use,held = train & (fold!=k), train & (fold==k)
        models = {arm:ridge(x[use,:p],delta[use]) for arm,p in ARMS.items()}
        for arm in rules:
            oof[arm][held] = vote(x[held],arm,models)
    trials = {arm:dict(delta=float((delta[train]*use[train]).mean()),switched=int(use[train].sum()))
              for arm,use in oof.items()}
    chosen = max(rules,key=lambda arm:trials[arm]["delta"])
    models = {arm:ridge(x[train,:p],delta[train]) for arm,p in ARMS.items()}
    waves = {}
    for name,mask in (("early",later & (t<=validation.TUNE_END)),("late",t>validation.TUNE_END)):
        if mask.sum()!=validation.EXPECTED[name][0]:
            raise ValueError("Invalid evaluation population")
        results = {}
        for arm in rules:
            yes = vote(x[mask],arm,models)
            values = baseline[mask]+yes*delta[mask]
            results[arm] = dict(ndcg=float(values.mean()), switched=int(yes.sum()),
                                paired=pool.pair(values, baseline[mask], owners[mask], feeds[mask]))
        waves[name] = results
    tree = json.loads((args.tree/"analysis.json").read_text())
    if tree["val_sha"]!=pool.digest(args.tree/"selected-val.parquet"):
        raise ValueError("The fitted tree differs from its OOF scores")
    recipe = dict(arms=ARMS, features=FEATURES, ridge=RIDGE, models=models, trials=trials,
                  fit_reference="source-only mean512", held_reference="issued SWA512", chosen=chosen,
                  waves=waves, tree_val_sha=tree["val_sha"], r02_val_sha=pool.digest(args.r02/"r02-val.parquet"),
                  incumbent_sha=json.loads(PUBLIC.read_text())["local_sha256"])
    write_json(args.report,recipe)
    print(chosen, trials, {w:r[chosen] for w,r in waves.items()},flush=True)


def test(args):
    recipe=json.loads(args.report.read_text())
    scorefile=args.tree/"selected-test.parquet"
    info=json.loads(scorefile.with_suffix(".json").read_text())
    if (info["matching_validation_sha"]!=recipe["tree_val_sha"] or info["sha256"]!=pool.digest(scorefile)
            or pool.digest(INCUMBENT)!=recipe["incumbent_sha"] or recipe["features"]!=FEATURES):
        raise ValueError("Test models or input definitions differ from fitted routing")
    pool.verify_r02_test(args.r02/"r02-test.parquet",recipe["r02_val_sha"])
    frame,start,x=read("test",args)
    frame=pool.join_exact(frame,INCUMBENT,"score","issued")
    choose=vote(x,recipe["chosen"],recipe["models"])
    rows=np.repeat(choose,np.diff(np.r_[start,len(frame)]))
    new=np.where(rows,frame["challenger"].to_numpy(),frame["issued"].to_numpy())
    dest=args.tree/"submission-confidence-switch.parquet"
    tmp=dest.with_suffix(".partial")
    write_submission(frame.select(pool.KEYS).with_columns(pl.Series("score",new)),RAW/"sample_submission.parquet",tmp)
    tmp.replace(dest)
    write_json(dest.with_suffix(".json"),dict(score_sha=pool.digest(dest),router_sha=pool.digest(args.report),
              switched_feeds=int(choose.sum()),replaced_rows=int(rows.sum())))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("fit","test"))
    p.add_argument("--step",type=int,required=True)
    p.add_argument("--r02",type=Path,default=Path(".cache/target040/graph-pool"))
    args=p.parse_args()
    args.tree=Path(f".cache/target040/reference-inputs/trees-{args.step}")
    args.report=Path(__file__).with_name(f"confidence-{args.step}.json")
    (fit if args.action=="fit" else test)(args)
