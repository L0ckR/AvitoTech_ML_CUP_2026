"""Calibrate one-item promotions and bound their held-out gain against the actual issued SWA512."""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import polars as pl

from evaluate import write_submission
from neural_prepare import write_json
from .. import validation
from ..donors.index import DEFAULT_CACHE
from ..full_graph import pool
from ..swing.measure import feature_table, ndcg, offsets
from ..swing.replacement import INCUMBENT, PUBLIC
from .bounds import CAPS, lower_bound

PROBABILITIES = (0., .1, .2, .35, .50)
SUPPORT = (0,2)
RAW = Path(".cache/target040/raw/competition")
SWING = Path(".cache/target040/swing")


def layout(split, scores):
    value = ["item_id","target"] if split == "val" else ["item_id"]
    raw = pl.read_parquet(sorted((RAW/split/"impressions").glob("part-*.parquet")),
                          columns=["feed_id","user_id","timestamp",*value])
    frame = raw.explode(value).sort(pool.KEYS)
    frame = pool.join_exact(frame,scores,"score","challenger")
    f, x = frame["feed_id"].to_numpy(),frame["challenger"].to_numpy().astype("f8")
    start,m = offsets(f)
    if len(m)!={"val":14423,"test":28595}[split] or frame.height!={"val":1389971,"test":2904806}[split]:
        raise ValueError("Incomplete ranking split")
    maximum = np.repeat(np.maximum.reduceat(x,start),m)
    top = np.minimum.reduceat(np.where(x==maximum,np.arange(len(x)),len(x)),start)
    confidence = 1./np.add.reduceat(np.exp(x-maximum),start)
    with (SWING/"compute.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        co = feature_table(RAW, SWING, DEFAULT_CACHE, split).select(*pool.KEYS,"common_max")
    q = frame[top].select(pool.KEYS).join(co,on=pool.KEYS,how="left",validate="1:1",maintain_order="left")
    if q["common_max"].null_count():
        raise ValueError("Missing support at the challenger's first item")
    common = np.rint(np.expm1(q["common_max"].to_numpy())).astype("i4")
    return frame,start,m,top,confidence,common


def bounds_archive(releases, size, k, y_top):
    output = np.empty((len(size),len(CAPS)),"f8")
    counted = {}
    for i, (m,n,metric,clicked) in enumerate(zip(size,k,releases,y_top,strict=True)):
        low, kind = lower_bound(int(m),int(n),float(metric))
        output[i] = low[int(clicked)]
        counted[kind] = counted.get(kind,0)+1
    return output,counted


def apply(scores, top, start, m, use, cap):
    result = scores.copy()
    hi = np.maximum.reduceat(scores,start)
    chosen = scores[top]
    # All tied candidates must fit under the rank cap. Ties elsewhere retain their original scores.
    last_tied_rank = np.add.reduceat((scores >= np.repeat(chosen,m)).astype("i4"),start)
    top_ties = np.add.reduceat((scores == np.repeat(hi,m)).astype("i4"),start)
    move = use & (last_tied_rank<=cap) & ((chosen<hi)|(top_ties>1))
    result[top[move]] = np.nextafter(hi[move],np.float32(np.inf))
    if not np.isfinite(result).all() or np.count_nonzero(scores!=result)!=int(move.sum()):
        raise ValueError("Unexpected changes to incumbent scores")
    return result,move


def screen(args):
    frame, start, m, top, confidence, common = layout("val",args.scores)
    feeds, ts, owners = (frame[n].to_numpy()[start] for n in ("feed_id","timestamp","user_id"))
    f = frame["feed_id"].to_numpy()
    y = frame["target"].to_numpy()
    k = np.add.reduceat(y,start,dtype=np.int64)
    archive = pl.DataFrame({"feed_id":feeds}).join(
        pl.read_parquet(validation.ARCHIVE,columns=["feed_id","mean512","issued_swa512","M","K"]),
        on="feed_id",how="left",validate="1:1",maintain_order="left")
    if not np.array_equal(archive["M"].to_numpy(),m) or not np.array_equal(archive["K"].to_numpy(),k):
        raise ValueError("Baseline archive uses different slate coordinates")
    later = ts>validation.FIT_END
    fit = ~later & ~np.isin(owners,np.unique(owners[later & (owners>0)]))
    if int(fit.sum())!=7533:
        raise ValueError("Validation calibration roster changed")
    ref = np.where(later,archive["issued_swa512"].to_numpy(),archive["mean512"].to_numpy())
    lower,method = bounds_archive(ref,m,k,y[top])
    # A second ranking with known logits checks the inequalities on actual full slates and every cap.
    frame = pool.join_exact(frame,args.check,"score","check")
    known = frame["check"].to_numpy()
    base = ndcg(f,y,known)
    check_lower,_ = bounds_archive(base,m,k,y[top])
    slacks = {}
    for j, cap in enumerate(CAPS):
        ranking,_ = apply(known,top,start,m,np.ones(len(m),bool),cap)
        delta = ndcg(f,y,ranking)-base
        error = float((delta-check_lower[:,j]).min())
        if error < -2e-12:
            raise ValueError(f"Observed promotion violates its lower bound, cap={cap}, slack={error}")
        slacks[str(cap)] = error
    trials = [dict(cap=0,probability=0.,support=0,feeds=0,min_mean_gain=0.)]
    for j, cap in enumerate(CAPS):
        for p in PROBABILITIES:
            for c in SUPPORT:
                use = (confidence>=p)&(common>=c)
                trials.append(dict(cap=cap,probability=p,support=c,feeds=int((use&fit).sum()),
                                   min_mean_gain=float((use[fit]*lower[fit,j]).mean())))
    chosen = max(trials,key=lambda t:t["min_mean_gain"])
    candidate = max((t for t in trials[1:] if t["feeds"]),key=lambda t:t["min_mean_gain"])
    use = (confidence>=chosen["probability"]) & (common>=chosen["support"]) & (chosen["cap"]>0)
    gain = use*lower[:,CAPS.index(chosen["cap"])] if chosen["cap"] else np.zeros(len(m))
    waves = {}
    for name,take in (("early",later&(ts<=validation.TUNE_END)),("late",ts>validation.TUNE_END)):
        if int(take.sum())!=validation.EXPECTED[name][0]:
            raise ValueError("Unexpected external wave")
        low = gain[take]
        paired = pool.pair(low,np.zeros_like(low),owners[take],feeds[take])
        waves[name] = dict(feeds=int(take.sum()), qualifying=int((use&take).sum()),
                           issued=float(ref[take].mean()), conservative_ndcg=float((ref[take]+low).mean()),
                           minimum_gain=paired)
    result = dict(selected=chosen, best_nonempty_trial=candidate, trials=trials, waves=waves,
                  methods=method, minimum_slack_on_known_graph=slacks,
                  fit_feeds=int(fit.sum()),scores_sha=pool.digest(args.scores),incumbent_sha=pool.digest(INCUMBENT),
                  ready=bool(chosen["cap"] and all(w["minimum_gain"]["delta"]>0 for w in waves.values())))
    write_json(args.output,result)
    print(chosen,candidate,waves,flush=True)


def predict(args):
    recipe = json.loads(args.recipe.read_text())
    forecast = json.loads(args.scores.with_suffix(".json").read_text())
    receipt = json.loads(PUBLIC.read_text())
    if (not recipe["ready"] or receipt["local_sha256"]!=pool.digest(INCUMBENT)
            or recipe["incumbent_sha"]!=receipt["local_sha256"] or
            forecast["matching_validation_sha"]!=recipe["scores_sha"] or forecast["sha256"]!=pool.digest(args.scores)):
        raise ValueError("Promotion is missing a positive validation bound or matching source files")
    frame,start,m,top,confidence,common = layout("test",args.scores)
    frame = pool.join_exact(frame,INCUMBENT,"score","incumbent")
    chosen = recipe["selected"]
    use = (confidence>=chosen["probability"]) & (common>=chosen["support"])
    score,move = apply(frame["incumbent"].to_numpy(),top,start,m,use,chosen["cap"])
    tmp = args.output.with_suffix(".partial")
    write_submission(frame.select(pool.KEYS).with_columns(pl.Series("score",score)),RAW/"sample_submission.parquet",tmp)
    tmp.replace(args.output)
    write_json(args.output.with_suffix(".json"),dict(qualifying=int(use.sum()),promoted=int(move.sum()),
               rows=len(score),feeds=len(m),sha256=pool.digest(args.output),incumbent_sha=recipe["incumbent_sha"]))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("fit","test"))
    p.add_argument("--scores",type=Path,required=True)
    p.add_argument("--check",type=Path)
    p.add_argument("--recipe",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    if args.action=="fit" and args.check is None:
        p.error("Provide a known reference forecast to audit every bound")
    if args.action=="test" and args.recipe is None:
        p.error("Provide the validation decision")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    (screen if args.action=="fit" else predict)(args)
