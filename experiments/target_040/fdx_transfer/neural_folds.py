"""Fit the FDX Graph192 adapter on the archived five buyer folds."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from evaluate import write_submission
from neural_prepare import write_json
from .. import validation
from ..full_graph import folds
from . import neural


KEYS = neural.KEYS


def fit_folds(args, val, source, recipe, historical, proof, raw, added):
    test_users = neural.read_feeds("test")["user_id"].to_numpy()
    banned = np.isin(val.user_ids, test_users[test_users > 0])
    groups = neural.upstream.user_folds(val.user_ids, recipe.n_folds)
    neural.upstream.check_folds(val.user_ids, groups)
    base = val.extra_values
    control = historical["proof"]
    if val.expanded_sha != control["expanded_sha"] or val.extra_names != control["inputs"]:
        raise ValueError("Frozen expanded Graph192 features changed")
    val.extra_names = [*val.extra_names, *added]
    parts, states, results = [], [], []
    for k, ((training, held), note) in enumerate(zip(groups, historical["folds"], strict=True)):
        training = val.time_order(training[~banned[training]])
        held = val.time_order(held)
        val.extra_values = base
        base_mean, base_std = val.scaler(training)
        identity = dict(fold=k, training_feeds=len(training), held_feeds=len(held), seed=control["seed"]+1009*k,
                        train_sha=folds.fingerprint(val.slates.feed[training]),
                        held_sha=folds.fingerprint(val.slates.feed[held]),
                        scale_sha=hashlib.sha256(base_mean.tobytes()+base_std.tobytes()).hexdigest())
        if any(note[key] != value for key, value in identity.items()):
            raise ValueError(f"Graph192 control fold {k} changed")
        fit_rows = np.repeat(np.isin(np.arange(len(val.feed_sizes)), training), val.feed_sizes)
        missing_mean = np.nanmean(raw[fit_rows], axis=0)
        val.extra_values = np.column_stack([base, np.where(np.isnan(raw), missing_mean, raw)])
        mean, std = val.scaler(training)
        if (not np.isfinite(val.extra_values).all() or not np.array_equal(mean[:len(base_mean)], base_mean)
                or not np.array_equal(std[:len(base_std)], base_std)):
            raise ValueError("Different base values or unavailable additional features")
        val.apply_scaler(mean,std)
        weight = args.run / f"fold-{k}.pt"
        predictions = args.run / f"held-{k}.parquet"
        receipt = predictions.with_suffix(".json")
        if not weight.exists():
            print(f"Fitting fold {k+1}/{recipe.n_folds} on {len(training):,} feeds", flush=True)
            model = neural.upstream.train_fold_model(source, val, training, identity["seed"], recipe)
            neural.atomic_save(weight, dict(proof=proof, fold=identity, model=model.state_dict(), mean=mean.tolist(),
                                           std=std.tolist(), missing_mean=missing_mean.tolist()))
            del model
        saved = torch.load(weight,map_location="cpu",weights_only=True)
        if saved["proof"] != proof or saved["fold"] != identity:
            raise ValueError("Different saved fold or feature sources")
        weight_sha = neural.pool.digest(weight)
        if not predictions.exists() or not receipt.exists():
            model = restore(source, saved, val, args)
            folds.save_frame(val.predict(model, held, max_feeds=args.predict_batch), predictions)
            write_json(receipt,dict(weight_sha=weight_sha,score_sha=neural.pool.digest(predictions)))
            del model
        prediction_receipt = json.loads(receipt.read_text())
        if prediction_receipt != dict(weight_sha=weight_sha, score_sha=neural.pool.digest(predictions)):
            raise ValueError("Saved held forecasts differ from their fold weights")
        part = pl.read_parquet(predictions)
        parts.append(part.with_columns(pl.lit(k,dtype=pl.Int8).alias("fold")))
        states.append(saved)
        results.append(dict(identity, **prediction_receipt))
        print(f"Scored fold {k+1}/{recipe.n_folds}, {part.height:,} OOF rows", flush=True)
    return pl.concat(parts).sort(KEYS), states, results


def restore(source, saved, split, args):
    model = neural.finetune.build_ranker(source, n_finetune_extras=len(split.extra_names)).to(args.device)
    model.use_validation_domain()
    model.load_state_dict(saved["model"])
    return model


def run(args):
    args.expanded = True
    args.output.mkdir(parents=True, exist_ok=True)
    args.run = args.output/"neural-folds-state"
    args.run.mkdir(parents=True, exist_ok=True)
    archive = args.source/f"folds-{args.step}-expanded"
    archived = json.loads((archive/"report.json").read_text())
    old = archived["proof"]
    source, source_sha = neural.finetune.source(args)
    recipe = neural.upstream.load_finetune_recipe()
    history = json.loads((args.output/"neural.json").read_text())
    args.predict_batch = archived.get("predict_batch", 64)
    if (source_sha != old["source_sha"] or asdict(recipe) != old["recipe"]
            or neural.pool.digest(archive/"oof.parquet") != archived["oof_sha"]
            or neural.pool.digest(Path(neural.upstream.__file__)) != old["implementation_sha"]
            or neural.pool.digest(args.items) != old["items_sha"]):
        raise ValueError("Unexpected archived Graph192 control or schedule")
    val = neural.finetune.EvaluationSplit("val", args)
    raw, _, added, val_sources, native_val = neural.extra_matrix(val,args,impute=False)
    if (added != history["training"]["added_columns"] or val_sources != history["training"]["val_sources"]
            or neural.pool.digest(val.r02_path) != old["source_r02_sha"]):
        raise ValueError("Expected the same FDX transfer inputs and matched expanded control")
    proof = dict(source_sha256=source_sha, inputs=[*val.extra_names, *added], recipe=asdict(recipe),
                 val_sources=val_sources, archived_oof_sha256=archived["oof_sha"], predict_batch=args.predict_batch,
                 mini_checkpoint_sha256=neural.pool.digest(args.pilot/"hybrid.pt"), device=args.device)
    oof, states, notes = fit_folds(args,val,source,recipe,archived,proof,raw,added)
    previous = pl.read_parquet(archive/"oof.parquet",columns=[*KEYS,"fold","adapted"])
    if not oof.select(*KEYS,"fold").equals(previous.select(*KEYS,"fold")):
        raise ValueError("OOF row keys or folds disagree with the archived control")
    f = oof["feed_id"].to_numpy()
    starts, _ = neural.offsets(f)
    score = neural.within_feed(oof["score"].to_numpy(),np.r_[starts,len(f)])
    labels = validation.read_labels(args.raw)
    val_feed = pl.DataFrame(dict(feed_id=val.slates.feed, user_id=val.user_ids))
    metric = oof.select(KEYS).with_columns(pl.Series("score",score)).join(
        labels,on=KEYS,how="left",validate="1:1",maintain_order="left").join(
        val_feed,on="feed_id",how="left",validate="m:1",maintain_order="left")
    y,t,u = (metric[k].to_numpy() for k in ("target","timestamp","user_id"))
    current, regular = (neural.ndcg(f,y,a) for a in (score,previous["adapted"].to_numpy()))
    waves = {}
    for name, mask in (("all", np.ones(len(starts),bool)),
                       ("early",(t[starts]>validation.FIT_END)&(t[starts]<=validation.TUNE_END)),
                       ("late",t[starts]>validation.TUNE_END)):
        if int(mask.sum()) != validation.EXPECTED[name][0]:
            raise ValueError("Unexpected OOF wave")
        waves[name] = dict(feeds=int(mask.sum()), transfer=float(current[mask].mean()), control=float(regular[mask].mean()),
                           paired=neural.pool.pair(current[mask],regular[mask],u[starts][mask],f[starts][mask]))
    val_file = args.output/"neural-folds-val.parquet"
    folds.save_frame(metric.select(*KEYS,"score"),val_file)
    report = dict(proof=proof,folds=notes,waves=waves,val_file=str(val_file),val_sha256=neural.pool.digest(val_file))
    marker = args.output/"neural-folds.json"
    write_json(marker,report)
    print(waves,flush=True)
    del val, metric, raw
    test = neural.finetune.EvaluationSplit("test",args)
    base = test.extra_values
    raw,_,test_added,test_sources,native_test = neural.extra_matrix(test,args,impute=False)
    if test_added != added or test.expanded_sha != old["expanded_sha"]:
        raise ValueError("Test features disagree with validated fields")
    neural.pool.verify_r02_test(test.r02_path, old["source_r02_sha"])
    provenance = neural.verify_trajectory_corpus(args.trajectory,native_val,native_test,
                      dict(val=val_sources["trajectory"], test=test_sources["trajectory"]))
    test.extra_names = proof["inputs"]
    keys = test.keys().sort(KEYS)
    starts, _ = neural.offsets(keys["feed_id"].to_numpy())
    bounds = np.r_[starts,len(keys)]
    average = np.zeros(len(keys),"f8")
    for k,saved in enumerate(states):
        fill = np.asarray(saved["missing_mean"],"f4")
        test.extra_values = np.column_stack([base,np.where(np.isnan(raw),fill,raw)])
        test.apply_scaler(np.asarray(saved["mean"],"f4"),np.asarray(saved["std"],"f4"))
        model = restore(source,saved,test,args)
        scores = test.predict(model,max_feeds=args.predict_batch)
        if not scores.select(KEYS).equals(keys):
            raise ValueError("Incomplete test forecast for a fold")
        average += neural.within_feed(scores["score"].to_numpy(),bounds)
        del model
        print(f"Scored test fold {k+1}/{len(states)}",flush=True)
    test_file = args.output/"neural-folds-test.parquet"
    pending = test_file.with_suffix(".partial")
    write_submission(keys.with_columns(pl.Series("score",(average/len(states)).astype("f4"))),
                     args.raw/"sample_submission.parquet", pending)
    pending.replace(test_file)
    report.update(test_file=str(test_file),test_sha256=neural.pool.digest(test_file),test_sources=test_sources,
                  trajectory_provenance=provenance)
    write_json(marker,report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cache = neural.CACHE
    parser.add_argument("--source",type=Path,default=cache/"graph192-601")
    parser.add_argument("--raw",type=Path,default=cache/"raw/competition")
    parser.add_argument("--r02-dir",type=Path,default=cache/"graph-pool")
    parser.add_argument("--items",type=Path,default=cache/"item-response/items.parquet")
    parser.add_argument("--pilot",type=Path,default=cache/"fdx-pilot-dec02")
    parser.add_argument("--trajectory",type=Path,default=cache/"trajectory/causal-65536/encoder192/step-6336")
    parser.add_argument("--output",type=Path,default=cache/"fdx-transfer-dec02")
    parser.add_argument("--step",type=int,default=512)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    neural.set_threads(4)
    run(args)


if __name__ == "__main__":
    main()
