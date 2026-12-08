"""Choose a co-buyer support threshold out of fold, then replay whole-feed replacements."""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import polars as pl

from evaluate import write_submission
from neural_prepare import write_json
from .. import validation
from ..full_graph import pool
from ..donors.index import DEFAULT_CACHE
from .measure import FEATURES, feature_table, fit, ndcg, offsets

THRESHOLDS = [None, 8, 4, 2, 1, 0]
INCUMBENT = validation.ARCHIVE.parents[1] / "submission-graph-mean-pool-512.parquet"
PUBLIC = validation.ARCHIVE.parents[1] / "public-result.json"


def inputs(args, split):
    frame, features, _, starts = pool.design(args, split)
    args.swing.mkdir(parents=True, exist_ok=True)
    with (args.swing / "compute.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        evidence = feature_table(args.raw, args.swing, DEFAULT_CACHE, split).select(*pool.KEYS, *FEATURES[:5])
    frame = frame.join(evidence, on=pool.KEYS, how="left", validate="1:1", maintain_order="left")
    if frame.height != evidence.height or frame["common_max"].null_count():
        raise ValueError("Missing evidence for a candidate")
    names = ["r02", "graph", "frequency", "position", *FEATURES[:5]]
    matrix = np.column_stack([features[n] if n in features else frame[n].to_numpy() for n in names])
    return frame, matrix, names, starts


def top_support(scores, common, start):
    sizes = np.diff(np.r_[start,len(scores)])
    maximum = np.maximum.reduceat(scores,start)
    rows = np.arange(len(scores))
    first = np.minimum.reduceat(np.where(scores == np.repeat(maximum,sizes), rows, len(scores)), start)
    if (first==len(scores)).any():
        raise ValueError("No top candidate")
    return np.rint(np.expm1(common[first])).astype("i4")


def apply_threshold(support, n):
    return support >= n if n is not None else np.zeros(len(support), dtype=bool)


def fit_rule(args):
    frame, matrix, names, starts = inputs(args,"val")
    f,u,t,y,h = [frame[k].to_numpy() for k in ("feed_id","user_id","timestamp","target","common_max")]
    later = t>validation.FIT_END
    train = ~later & ~np.isin(u, np.unique(u[later & (u>0)]))
    if int(train[starts].sum()) != 7533:
        raise ValueError("Invalid fit roster")
    train_ids = f[train]
    local = matrix[train]
    known = u[train].astype("i8")
    clusters = np.where(known>0, known, -train_ids.astype("i8")-1)
    folds = clusters % 4
    oof = np.full(len(train_ids),np.nan,"f4")
    for i in range(4):
        scores, _ = fit(local, y[train], train_ids, folds!=i)
        oof[folds==i] = scores[folds==i]
    scores, weights = fit(matrix,y,f,train)
    source = pl.DataFrame({"feed_id":f[starts]}).join(
        pl.read_parquet(validation.ARCHIVE,columns=["feed_id","mean512","issued_swa512"]),
        on="feed_id",how="left",validate="1:1",maintain_order="left")
    base_fit = source["mean512"].to_numpy()[train[starts]]
    train_start, _ = offsets(train_ids)
    support_oof = top_support(oof,h[train],train_start)
    gain_oof = ndcg(train_ids,y[train],oof) - base_fit
    trials = []
    for threshold in THRESHOLDS:
        change = apply_threshold(support_oof,threshold)
        trials.append(dict(threshold=threshold, feeds=int(change.sum()), mean_delta=float((gain_oof*change).mean())))
    best = max(trials,key=lambda variant:variant["mean_delta"])["threshold"]
    support = top_support(scores,h,starts)
    replace = apply_threshold(support,best)
    new = ndcg(f,y,scores)
    baseline = source["issued_swa512"].to_numpy()
    waves = {}
    for wave, condition in (("early",later & (t<=validation.TUNE_END)),("late",t>validation.TUNE_END)):
        mask = condition[starts]
        original = baseline[mask]
        revised = np.where(replace[mask],new[mask],original)
        if not np.isfinite(revised).all() or mask.sum()!=validation.EXPECTED[wave][0]:
            raise ValueError("Missing exact issued metric")
        paired = pool.pair(revised, original, u[starts][mask], f[starts][mask])
        waves[wave] = dict(feeds=int(mask.sum()), switched=int(replace[mask].sum()),
                           full_replacement=float(new[mask].mean()), issued=float(original.mean()),
                           selected=float(revised.mean()), paired=paired)
    job = json.loads(args.graph.with_suffix(".json").read_text())
    if job["prediction_sha256"] != pool.digest(args.graph):
        raise ValueError("Graph record differs")
    result = dict(threshold=best, fit_feeds=len(train_start), oof_folds=4, calibration=trials, inputs=names,
                  weights=weights, waves=waves, graph_model_sha256=job["model_sha256"],
                  item_table_sha256=pool.digest(args.items), r02_validation_sha256=pool.digest(args.r02),
                  selected_for_test=all(w["paired"]["delta"] > 0 for w in waves.values()))
    write_json(args.output,result)
    print(json.dumps(dict(chosen=best,waves=waves)),flush=True)


def infer(args):
    recipe = json.loads(args.recipe.read_text())
    if not recipe["selected_for_test"]:
        raise ValueError("Calibration and held comparison did not select this ranking")
    if (pool.digest(INCUMBENT) != json.loads(PUBLIC.read_text())["downloaded_ods_sha256"]
            or pool.digest(args.items) != recipe["item_table_sha256"]):
        raise ValueError("Unexpected source file")
    info = json.loads(args.graph.with_suffix(".json").read_text())
    if info["model_sha256"]!=recipe["graph_model_sha256"] or info["prediction_sha256"]!=pool.digest(args.graph):
        raise ValueError("Graph test predictions differ from calibration")
    frame,matrix,names,start = inputs(args,"test")
    if names!=recipe["inputs"]:
        raise ValueError("Column order changed")
    score = (matrix@np.asarray(recipe["weights"])).astype("f4")
    selected = apply_threshold(top_support(score,frame["common_max"].to_numpy(),start),recipe["threshold"])
    original = pool.join_exact(frame.select(pool.KEYS),INCUMBENT,"score","issued")
    choose = np.repeat(selected,np.diff(np.r_[start,len(frame)]))
    out = original.select(pool.KEYS).with_columns(pl.Series("score",np.where(choose,score,original["issued"].to_numpy())))
    tmp = args.output.with_suffix(".partial")
    write_submission(out,args.raw/"sample_submission.parquet",tmp)
    written = pl.read_parquet(tmp)
    if (written.schema!={"feed_id":pl.Int32,"item_id":pl.Int32,"score":pl.Float32} or
            written.height!=2904806 or written["feed_id"].n_unique()!=28595):
        raise ValueError("Invalid test output")
    tmp.replace(args.output)
    write_json(args.output.with_suffix(".json"), dict(switched_feeds=int(selected.sum()), changed_scope_rows=int(choose.sum()),
               feeds=28595,rows=2904806,sha256=pool.digest(args.output),recipe_sha256=pool.digest(args.recipe)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("fit","test"))
    p.add_argument("--raw",type=Path,default=Path(".cache/target040/raw/competition"))
    p.add_argument("--swing",type=Path,default=Path(".cache/target040/swing"))
    p.add_argument("--items",type=Path,default=Path(".cache/target040/item-response/items.parquet"))
    p.add_argument("--r02",type=Path)
    p.add_argument("--r02-column")
    p.add_argument("--graph",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--recipe",type=Path)
    a=p.parse_args()
    if a.r02 is None:
        a.r02 = pool.DEFAULT_R02 if a.mode=="fit" else Path(".cache/target040/graph-pool/r02-test.parquet")
    if not a.r02_column:
        a.r02_column = "pretrained" if a.r02==pool.DEFAULT_R02 else "score"
    if a.mode=="test" and not a.recipe:
        p.error("Select a recipe evaluated on the two held-out waves")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    (fit_rule if a.mode=="fit" else infer)(a)
