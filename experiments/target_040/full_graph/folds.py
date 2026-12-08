"""Evaluate one published-style fine-tune per buyer fold and average the five models on test."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from avito_ranker.training import finetune as upstream

from evaluate import write_submission
from neural_prepare import write_json
from .. import validation
from ..swing.measure import ndcg, offsets
from ..warm_adaptation.run import within_feed
from . import finetune as temporal, pool, swap_loss
from .train import atomic_save


def fingerprint(ids):
    return hashlib.sha256(np.sort(ids).astype("<i8").tobytes()).hexdigest()


def save_frame(frame, path):
    tmp = path.with_suffix(".partial")
    frame.write_parquet(tmp)
    tmp.replace(path)


def blends(frame, adapted):
    f = frame["feed_id"].to_numpy()
    starts,_ = offsets(f)
    off = np.r_[starts,len(f)]
    source = within_feed(frame["source"].to_numpy(),off)
    half = .5*(source+adapted)
    return {"source":source,"adapted":adapted,"half_adapted":half,
            "with_r02":(.7*within_feed(half,off)+.3*frame["r02"].to_numpy()).astype("f4")}


def fit(args):
    checkpoint,source_sha = temporal.source(args)
    src = temporal.EvaluationSplit("val",args)
    recipe = upstream.load_finetune_recipe()
    folds = upstream.user_folds(src.user_ids,recipe.n_folds)
    upstream.check_folds(src.user_ids,folds)
    test_users = pl.scan_parquet(sorted((args.raw/"test/impressions").glob("part-*.parquet"))).select(
        "user_id").unique().collect()["user_id"].to_numpy()
    banned = np.isin(src.user_ids,test_users[test_users>0])
    counts = np.zeros(len(src.user_ids),"i1")
    proof = dict(source_sha=source_sha,step=args.step,seed=args.seed,recipe=vars(recipe),inputs=src.extra_names,
                 source_r02_sha=pool.digest(src.r02_path),items_sha=pool.digest(args.items),
                 implementation_sha=pool.digest(Path(upstream.__file__)),device=args.device)
    if args.expanded:
        proof["expanded_sha"] = src.expanded_sha
    if getattr(args, "encoder_dir", None):
        proof.update(encoder_sha=src.encoder_sha, encoder_val_sha=pool.digest(args.encoder_dir / "val.parquet"))
    if args.swap_loss:
        proof["swap_loss_sha"]=pool.digest(Path(swap_loss.__file__))
    pieces,notes = [],[]
    predict_batch = args.predict_batch or 64
    for k,(train,held) in enumerate(folds):
        train = src.time_order(train[~banned[train]])
        held = src.time_order(held)
        if np.intersect1d(src.user_ids[train][src.user_ids[train]>0],src.user_ids[held]).size or np.any(banned[train]):
            raise ValueError("Buyer crosses a fold or the test exclusion")
        counts[held] += 1
        mean,std = src.scaler(train)
        note = dict(fold=k,training_feeds=len(train),held_feeds=len(held),train_sha=fingerprint(src.slates.feed[train]),
                    held_sha=fingerprint(src.slates.feed[held]),seed=args.seed+1009*k,
                    scale_sha=hashlib.sha256(mean.tobytes()+std.tobytes()).hexdigest())
        weight_path = args.run/f"fold-{k}.pt"
        predictions = args.run/f"held-{k}.parquet"
        marker = predictions.with_suffix(".json")
        src.apply_scaler(mean,std)
        if not weight_path.exists():
            with swap_loss.objective(args.swap_loss):
                model = upstream.train_fold_model(checkpoint,src,train,note["seed"],recipe)
            atomic_save(weight_path,dict(proof=proof,fold=note,model=model.state_dict(),
                                         mean=mean.tolist(),std=std.tolist()))
            del model
        saved = torch.load(weight_path,map_location="cpu",weights_only=True)
        if saved["proof"]!=proof or saved["fold"]!=note:
            raise ValueError("Fold roster, recipe or source weights changed")
        weight_sha = pool.digest(weight_path)
        if not marker.exists():
            model = temporal.restore_model(checkpoint,saved["model"],args)
            table = src.predict(model,held,max_feeds=predict_batch)
            save_frame(table,predictions)
            receipt = dict(weight_sha=weight_sha,score_sha=pool.digest(predictions))
            if predict_batch != 64:
                receipt["predict_batch"] = predict_batch
            write_json(marker,receipt)
            del model
        receipt = json.loads(marker.read_text())
        if (receipt["weight_sha"]!=weight_sha or receipt["score_sha"]!=pool.digest(predictions)
                or receipt.get("predict_batch",64)!=predict_batch):
            raise ValueError("OOF predictions differ from the recorded fold")
        table = pl.read_parquet(predictions).with_columns(pl.lit(k,dtype=pl.Int8).alias("fold"))
        if table["feed_id"].n_unique()!=len(held) or table.height!=src.feed_sizes[held].sum():
            raise ValueError("Incomplete fold predictions")
        notes.append(dict(**note,**receipt))
        pieces.append(table)
        print("fold",k,len(train),len(held),table.height,flush=True)
    if not np.all(counts==1):
        raise ValueError("Expected one OOF score per buyer feed")
    frame = pl.concat(pieces).sort(pool.KEYS)
    labels = validation.read_labels(args.raw)
    frame = frame.join(labels,on=pool.KEYS,validate="1:1",how="left",maintain_order="left").join(
        pl.DataFrame(dict(feed_id=src.slates.feed,user_id=src.user_ids)),on="feed_id",
        how="left",validate="m:1",maintain_order="left")
    if frame.height!=validation.EXPECTED["all"][1] or frame.null_count().to_numpy().any():
        raise ValueError("OOF labels or official candidates are incomplete")
    graph = args.source/f"mean-{args.step}-val.parquet"
    frame = pool.join_exact(frame,graph,"score","source")
    frame = pool.join_exact(frame,src.r02_path,"score","r02")
    f,y,t,u = [frame[k].to_numpy() for k in ("feed_id","target","timestamp","user_id")]
    starts,_ = offsets(f)
    z = within_feed(frame["score"].to_numpy(),np.r_[starts,len(f)])
    scores = blends(frame,z)
    values = {k:ndcg(f,y,v) for k,v in scores.items()}
    control = (f"folds-{args.step}" + ("-expanded" if getattr(args,"encoder_dir",None) and args.expanded else "") +
               temporal.seed_suffix(args.seed))
    regular_path = args.source/control/"oof.parquet"
    if args.swap_loss:
        regular_path=args.run.with_name(args.run.name.removesuffix("-swap"))/"oof.parquet"
    if args.swap_loss or ((args.expanded or getattr(args,"encoder_dir",None)) and regular_path.is_file()):
        prior = json.loads(regular_path.with_name("report.json").read_text())
        if args.swap_loss and {k:v for k,v in proof.items() if k!="swap_loss_sha"}!=prior["proof"]:
            raise ValueError("Loss control differs in source, feature set, optimizer schedule or seed")
        if prior["proof"]["source_sha"] != source_sha or prior["oof_sha"] != pool.digest(regular_path):
            raise ValueError("Unrecognized control fine-tune")
        for actual, expected in zip(notes,prior["folds"],strict=True):
            if any(actual[k] != expected[k] for k in ("train_sha","held_sha","seed")):
                raise ValueError("Fold assignments or seed differ from the control")
        regular = pl.read_parquet(regular_path)
        if not frame.select(*pool.KEYS,"fold").equals(regular.select(*pool.KEYS,"fold")):
            raise ValueError("Control candidates or folds differ")
        for arm in ("adapted","with_r02"):
            values["regular_"+arm] = ndcg(f,y,regular[arm].to_numpy())
    archive = pl.DataFrame(dict(feed_id=f[starts])).join(
        pl.read_parquet(validation.ARCHIVE,columns=["feed_id","issued_swa512"]),
        on="feed_id",how="left",validate="1:1",maintain_order="left")["issued_swa512"].to_numpy()
    waves = {}
    for name,mask in (("all",np.ones(len(starts),bool)),("early",(t[starts]>validation.FIT_END)&(t[starts]<=validation.TUNE_END)),
                      ("late",t[starts]>validation.TUNE_END)):
        observed = {k:v[mask] for k,v in values.items()}
        pairs = [("adapted","source"),("half_adapted","source"),("with_r02","source")]
        if "regular_adapted" in values:
            pairs.extend([("adapted","regular_adapted"),("with_r02","regular_with_r02")])
        if name!="all":
            observed["issued_swa512"] = archive[mask]
            pairs.append(("with_r02","issued_swa512"))
        if mask.sum()!=validation.EXPECTED[name][0] or not all(np.isfinite(v).all() for v in observed.values()):
            raise ValueError("Unexpected OOF population")
        waves[name] = dict(feeds=int(mask.sum()),ndcg={k:float(v.mean()) for k,v in observed.items()},
                           paired={a+"_minus_"+b:pool.pair(observed[a],observed[b],u[starts][mask],f[starts][mask])
                                   for a,b in pairs})
    out = args.run/"oof.parquet"
    save_frame(frame.select(*pool.KEYS,"fold").with_columns(*[pl.Series(k,v) for k,v in scores.items()]),out)
    report = dict(proof=proof,folds=notes,waves=waves,graph_val_sha=pool.digest(graph),oof_sha=pool.digest(out),
                  validation_design="five buyer folds across both days, with one fine-tune seed per fold")
    if predict_batch != 64:
        report["predict_batch"] = predict_batch
    if "regular_adapted" in values:
        report["paired_control"] = dict(path=str(regular_path), oof_sha=prior["oof_sha"])
    write_json(args.run/"report.json",report)
    write_json(temporal.report_path(args),report)
    print({k:v["ndcg"] for k,v in waves.items()},flush=True)


def test(args):
    report = json.loads((args.run/"report.json").read_text())
    predict_batch = report.get("predict_batch",64)
    if args.predict_batch is not None and args.predict_batch!=predict_batch:
        raise ValueError("Test inference batch size differs from the held-out run")
    checkpoint,source_sha = temporal.source(args)
    proof = report["proof"]
    if proof["source_sha"]!=source_sha or proof["items_sha"]!=pool.digest(args.items):
        raise ValueError("Fold inputs differ from validation")
    pool.verify_r02_test(args.r02_dir/"r02-test.parquet",proof["source_r02_sha"])
    graph = args.source/f"mean-{args.step}-test.parquet"
    pool.verify_model_pair(args.source/f"mean-{args.step}-val.parquet",graph,report["graph_val_sha"])
    src = temporal.EvaluationSplit("test",args)
    if args.expanded and src.expanded_sha != proof["expanded_sha"]:
        raise ValueError("Additional columns changed between fine-tuning and test")
    if getattr(args, "encoder_dir", None) and (src.encoder_sha != proof["encoder_sha"] or
            pool.digest(args.encoder_dir / "val.parquet") != proof["encoder_val_sha"]):
        raise ValueError("Frozen history encoder differs from the fold validation")
    frame = src.keys().sort(pool.KEYS)
    frame = pool.join_exact(frame,graph,"score","source")
    frame = pool.join_exact(frame,src.r02_path,"score","r02")
    start,_ = offsets(frame["feed_id"].to_numpy())
    off = np.r_[start,len(frame)]
    adapted = np.zeros(len(frame),"f8")
    for note in report["folds"]:
        path = args.run/f"fold-{note['fold']}.pt"
        if pool.digest(path)!=note["weight_sha"]:
            raise ValueError("Unrecognized fold checkpoint")
        fold = torch.load(path,map_location="cpu",weights_only=True)
        src.apply_scaler(np.array(fold["mean"],"f4"),np.array(fold["std"],"f4"))
        model = temporal.restore_model(checkpoint,fold["model"],args)
        result = src.predict(model,max_feeds=predict_batch)
        if not result.select(pool.KEYS).equals(frame.select(pool.KEYS)):
            raise ValueError("Fold forecast disagrees with official keys")
        adapted += within_feed(result["score"].to_numpy(),off)
        del model
    score = blends(frame,(adapted/len(report["folds"])).astype("f4"))[args.variant]
    dest = args.run/f"submission-{args.variant}.parquet"
    tmp = dest.with_suffix(".partial")
    write_submission(frame.select(pool.KEYS).with_columns(pl.Series("score",score)),args.raw/"sample_submission.parquet",tmp)
    tmp.replace(dest)
    write_json(dest.with_suffix(".json"),dict(score_sha=pool.digest(dest),matching_oof=report["oof_sha"],variant=args.variant))
    print(dest,pool.digest(dest),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("fit","test"))
    p.add_argument("--step",type=int,required=True)
    p.add_argument("--expanded",action="store_true")
    p.add_argument("--swap-loss",action="store_true",help="Mix full-list NDCG-weighted comparisons with click cross-entropy")
    p.add_argument("--encoder-dir",type=Path)
    p.add_argument("--source",type=Path,default=Path(".cache/target040/graph192-601"))
    p.add_argument("--raw",type=Path,default=Path(".cache/target040/raw/competition"))
    p.add_argument("--r02-dir",type=Path,default=Path(".cache/target040/graph-pool"))
    p.add_argument("--items",type=Path,default=Path(".cache/target040/item-response/items.parquet"))
    p.add_argument("--seed",type=int,default=3407)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--cuda-memory-gib",type=float,default=4.4)
    p.add_argument("--predict-batch",type=int,help="Maximum feeds per inference batch, saved for test replay")
    p.add_argument("--variant",choices=("adapted","half_adapted","with_r02"),default="with_r02")
    args=p.parse_args()
    if args.predict_batch is not None and not 1 <= args.predict_batch <= 64:
        p.error("Use one to 64 feeds per prediction batch")
    args.run = args.source/(f"folds-{args.step}" + ("-expanded" if args.expanded else "") +
                           temporal.trajectory.suffix(args.encoder_dir) + temporal.seed_suffix(args.seed) + ("-swap" if args.swap_loss else ""))
    args.run.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    if args.device=="cuda":
        total=torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.,args.cuda_memory_gib*2**30/total))
    with (args.run/(args.action+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (fit if args.action=="fit" else test)(args)
