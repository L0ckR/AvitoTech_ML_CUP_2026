"""Pool source rankers or average buyer-held-out fine-tunes with fixed, label-independent weights."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import polars as pl
from avito_ranker.data import flatten

from evaluate import write_submission
from neural_prepare import write_json
from .. import validation
from ..swing.measure import fit, ndcg, offsets
from ..warm_adaptation.run import within_feed
from . import pool
from .folds import save_frame


FOLD_VARIANTS = ("adapted","half_adapted","with_r02")


def ensemble_member(folder, split):
    report = json.loads((folder/"recipe.json").read_text())
    identity = report["identity"]
    sha = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    origin = folder/"val.parquet"
    if sha != report["model_sha"] or pool.digest(origin) != report["val_sha"]:
        raise ValueError("Ensemble recipe or out-of-fold predictions changed")
    held = [s if isinstance(s,str) else s["held_sha"] for s in identity["folds"]]
    if len(set(held)) != 5 or any(s["held_folds"] != held for s in identity["sources"].values() if "held_folds" in s):
        raise ValueError("The ensemble and its adapters must share five buyer folds")
    proof = dict(root=str(folder),step="ensemble",weights_sha=sha,val_sha=report["val_sha"],held_folds=held)
    if split == "val":
        return origin,"score",proof
    path = folder/"test.parquet"
    cert = json.loads(path.with_suffix(".json").read_text())
    if (cert["matching_val_sha"] != proof["val_sha"] or cert["model_sha256"] != sha or
            cert["prediction_sha256"] != pool.digest(path) or cert["rows"] != 2904806):
        raise ValueError("Ensemble test predictions differ from their validated recipe")
    return path,"score",proof


def fold_member(folder, variant, split):
    report = json.loads((folder/"report.json").read_text())
    origin = folder/"oof.parquet"
    hashes = [pool.digest(folder/f"fold-{note['fold']}.pt") for note in report["folds"]]
    if hashes != [note["weight_sha"] for note in report["folds"]] or pool.digest(origin) != report["oof_sha"]:
        raise ValueError("Fold weights or out-of-fold predictions changed")
    if len(hashes) != 5 or sum(note["held_feeds"] for note in report["folds"]) != 14423:
        raise ValueError("Incomplete buyer-fold pool")
    proof = dict(root=str(folder),step=variant,weights_sha=hashlib.sha256("".join(hashes).encode()).hexdigest(),
                 val_sha=report["oof_sha"],held_folds=[note["held_sha"] for note in report["folds"]])
    if split == "val":
        return origin, variant, proof
    path = folder/f"submission-{variant}.parquet"
    cert = json.loads(path.with_suffix(".json").read_text())
    if cert["score_sha"]!=pool.digest(path) or cert["matching_oof"]!=proof["val_sha"] or cert["variant"]!=variant:
        raise ValueError("Fold-averaged test forecast differs from its out-of-fold counterpart")
    return path,"score",proof


def read(split, members, raw):
    if split == "val":
        frame = validation.read_labels(raw).sort(pool.KEYS).join(flatten.read_feeds(split).select("feed_id","user_id"),
                    on="feed_id",how="left",validate="m:1",maintain_order="left")
    else:
        frame = pl.read_parquet(raw/"sample_submission.parquet",columns=pool.KEYS).sort(pool.KEYS)
    proof = {}
    for name,root,number in members:
        if number in FOLD_VARIANTS or number == "ensemble":
            path, column, proof[name] = (ensemble_member(Path(root),split) if number == "ensemble"
                                         else fold_member(Path(root),number,split))
            frame = pool.join_exact(frame,path,column,name)
            continue
        folder, n = Path(root), int(number)
        weight = folder/f"mean-{n}.pt"
        origin = folder/f"mean-{n}-val.parquet"
        path = folder/f"mean-{n}-{split}.parquet"
        record = json.loads(path.with_suffix(".json").read_text())
        if record["model_sha256"] != pool.digest(weight) or record["prediction_sha256"] != pool.digest(path):
            raise ValueError(f"Inconsistent {name} model or predictions")
        if split == "test":
            pool.verify_model_pair(origin,path,pool.digest(origin))
        frame = pool.join_exact(frame,path,"score",name)
        proof[name] = dict(root=root,step=n,weights_sha=record["model_sha256"],val_sha=pool.digest(origin))
    folds = [d["held_folds"] for d in proof.values() if "held_folds" in d]
    if folds and any(f != folds[0] for f in folds):
        raise ValueError("Fine-tuned members did not hold out the same buyers")
    if frame.height != (validation.EXPECTED["all"][1] if split=="val" else 2904806) or frame.null_count().to_numpy().any():
        raise ValueError("Unexpected official prediction roster")
    starts, sizes = offsets(frame["feed_id"].to_numpy())
    off = np.r_[starts,len(frame)]
    x = np.column_stack([within_feed(frame[name].to_numpy(),off) for name in proof])
    return frame, x, starts, sizes, proof


def calibrate(args):
    frame,x,start,sizes,proof = read("val",args.member,args.raw)
    names = list(proof)
    first = names[0]
    f,u,t,y = [frame[k].to_numpy() for k in ("feed_id","user_id","timestamp","target")]
    later = t > validation.FIT_END
    test_u = flatten.read_feeds("test")["user_id"].to_numpy()
    excluded = np.unique(np.r_[u[later & (u>0)],test_u[test_u>0]])
    keep = ~later & ~np.isin(u,excluded)
    if int(keep[start].sum()) != 7492:
        raise ValueError("Unexpected earlier buyer roster")
    score = {k:frame[k].to_numpy() for k in names}
    score["equal"] = x.mean(axis=1)
    coef = [1 / len(names)] * len(names)
    choices = [first,"equal"]
    if args.weights is not None:
        coef = args.weights
        score["prespecified"] = (x @ np.asarray(coef)).astype("f4")
    if not args.fixed:
        cluster = np.where(u>0,u.astype("i8"),-1-f.astype("i8"))
        folded = cluster % 4
        fitted, coef = fit(x,y,f,keep,nonnegative=True)
        for j in range(4):
            hold = keep & (folded == j)
            applied,_ = fit(x,y,f,keep & ~hold,nonnegative=True)
            fitted[hold] = applied[hold]
        score["weighted"] = fitted
        choices.append("weighted")
    vals = {k:ndcg(f,y,v) for k,v in score.items()}
    fit_values = {} if args.fixed else {k:float(vals[k][keep[start]].mean()) for k in choices}
    chosen = ("prespecified" if args.weights is not None else "equal") if args.fixed else max(fit_values,key=fit_values.get)
    selected = args.run/"val.parquet"
    save_frame(frame.select(pool.KEYS).with_columns(pl.Series("score",score[chosen])),selected)
    archive = pl.DataFrame(dict(feed_id=f[start])).join(pl.read_parquet(validation.ARCHIVE,columns=["feed_id","issued_swa512"]),
                    on="feed_id",how="left",validate="1:1",maintain_order="left")["issued_swa512"].to_numpy()
    waves = {}
    for wave, mask in (("all",np.ones(len(start),bool)),("early",later[start]&(t[start]<=validation.TUNE_END)),
                       ("late",t[start]>validation.TUNE_END)):
        observed = {k:v[mask] for k,v in vals.items()}
        pairs = [(k,first) for k in score if k!=first]
        pairs.extend(args.pair)
        if wave != "all":
            observed["issued_swa512"] = archive[mask]
            pairs.append((chosen,"issued_swa512"))
        if mask.sum() != validation.EXPECTED[wave][0] or not all(np.isfinite(v).all() for v in observed.values()):
            raise ValueError("Incomplete held wave")
        waves[wave] = dict(feeds=int(mask.sum()),ndcg={k:float(v.mean()) for k,v in observed.items()},
                           paired={a+"_minus_"+b:pool.pair(observed[a],observed[b],u[start][mask],f[start][mask]) for a,b in pairs})
    identity = dict(members=proof,columns=names,selection=chosen,coefficients=coef)
    if args.fixed and args.weights is None:
        identity["fixed_equal"] = True
    sha = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    report = dict(identity=identity,waves=waves,fit_feeds=int(keep[start].sum()),fit_rows=int(keep.sum()),
                  fit_ndcg=fit_values,model_sha=sha,val_sha=pool.digest(selected),
                  validation_design="Earlier calibration scores cross-fitted by buyer. Later waves use all earlier eligible buyers.")
    if args.fixed:
        report.update(fit_feeds=0,fit_rows=0,validation_design="Fixed weights on within-feed z-scores. Fine-tunes are out of fold on validation.")
    write_json(args.run/"val.json",dict(model_sha256=sha,prediction_sha256=report["val_sha"],rows=len(frame)))
    write_json(args.run/"recipe.json",report)
    write_json(Path(__file__).with_name("peers-"+args.name+".json"),report)
    print(chosen,coef,{w:v["ndcg"] for w,v in waves.items()},flush=True)


def forecast(args):
    report = json.loads((args.run/"recipe.json").read_text())
    identity = report["identity"]
    members = [[k,identity["members"][k]["root"],identity["members"][k]["step"]] for k in identity["columns"]]
    frame,x,_,_,proof = read("test",members,args.raw)
    if proof != identity["members"] or report["val_sha"] != pool.digest(args.run/"val.parquet"):
        raise ValueError("Test and validation ensemble lineages differ")
    chosen = identity["selection"]
    if chosen in ("weighted","prespecified"):
        scores = (x @ np.asarray(identity["coefficients"])).astype("f4")
    elif chosen == "equal":
        scores = x.mean(axis=1)
    else:
        scores = frame[chosen].to_numpy()
    dest = args.run/"test.parquet"
    tmp = dest.with_suffix(".partial")
    write_submission(frame.select(pool.KEYS).with_columns(pl.Series("score",scores)),args.raw/"sample_submission.parquet",tmp)
    tmp.replace(dest)
    write_json(dest.with_suffix(".json"),dict(model_sha256=report["model_sha"],prediction_sha256=pool.digest(dest),
                                              matching_val_sha=report["val_sha"],rows=len(frame)))
    print(dest,pool.digest(dest),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("fit","test"))
    parser.add_argument("--name",required=True)
    parser.add_argument("--member",nargs=3,action="append",default=[],metavar=("NAME","RUN","STEP"))
    parser.add_argument("--pair",nargs=2,action="append",default=[])
    parser.add_argument("--fixed",action="store_true",help="Use uniform weights without calibration or model selection")
    parser.add_argument("--weights",type=float,nargs="+",help="Prespecified positive weights in member order, summing to one")
    parser.add_argument("--raw",type=Path,default=Path(".cache/target040/raw/competition"))
    args=parser.parse_args()
    names=[a[0] for a in args.member]
    if not re.fullmatch("[a-zA-Z0-9_-]+",args.name):
        parser.error("Use a plain experiment name")
    if args.weights is not None and (args.action!="fit" or not args.fixed or len(args.weights)!=len(names) or
            not np.isfinite(args.weights).all() or min(args.weights)<=0 or not np.isclose(sum(args.weights),1.,rtol=0.,atol=1e-9)):
        parser.error("Use --weights with --fixed at fit time, one positive weight per member summing to one")
    if args.action=="fit" and any(number in (*FOLD_VARIANTS,"ensemble") for _,_,number in args.member) and not args.fixed:
        parser.error("Pools containing buyer-fold fine-tunes require fixed weights")
    if args.action=="fit" and (len(names)<2 or len(set(names))!=len(names) or set(names)&{"equal","weighted","prespecified","issued_swa512"}
                                or any(k not in names for pair in args.pair for k in pair)):
        parser.error("Use distinct source members and compare members named in this experiment")
    args.run=Path(".cache/target040/peer-pools")/args.name
    args.run.mkdir(parents=True,exist_ok=True)
    with (args.run/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (calibrate if args.action=="fit" else forecast)(args)
