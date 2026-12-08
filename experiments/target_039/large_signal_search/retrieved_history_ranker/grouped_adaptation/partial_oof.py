"""Measure the graph branch on fully available buyer-held folds, with no historical parent."""
import argparse
import hashlib
import json
import time

import numpy as np
import polars as pl
import torch

from . import evaluate as adaptation, roster, run
from .. import evaluate as ev, seed_pool
from ..weight_average import collect, evaluate as study, forecast


DEST = run.HERE / "partial-oof.json"


def ready():
    return [k for k in range(5) if all((run.WORK / f"fold{k}" / f"{seed}-val.json").is_file()
                                       for seed in collect.SEEDS)]


def held_forecast(fold, seed, registry, keys, nrows, source_sha, inputs_sha):
    folder = run.WORK / f"fold{fold}"
    path = folder / f"{seed}-val.parquet"
    note = json.loads(path.with_suffix(".json").read_text())
    weight = folder / f"adapted-{seed}.pt"
    if note["sha"] != ev.sha(path) or note["weights_sha"] != ev.sha(weight):
        raise ValueError(f"OOF forecast or checkpoint changed: {fold}/{seed}")
    ckpt = torch.load(weight, map_location="cpu", weights_only=True)
    proof = ckpt["proof"]
    if any(note.get(k) != v for k, v in proof.items()):
        raise ValueError("The prediction receipt belongs to a different training run")
    mask = registry.fold == fold
    fit_hash = run.ids_sha(registry.feed[~mask])
    held_hash = run.ids_sha(registry.feed[mask])
    scaler = np.asarray(ckpt["mean"], "<f4").tobytes() + np.asarray(ckpt["std"], "<f4").tobytes()
    expected = dict(seed=seed, fold=fold, split="val", source=source_sha, source_stage=200, device="cpu",
                    fit_feeds=int((~mask).sum()), held_feeds=int(mask.sum()), fit_sha=fit_hash, held_sha=held_hash,
                    fit_inputs_sha=inputs_sha, prediction_inputs_sha=inputs_sha, rows=nrows,
                    optimizer_steps=ckpt["steps"], published_trainer_blob=roster.FT_BLOB,
                    scale_sha=hashlib.sha256(scaler).hexdigest())
    if any(note[k] != v for k, v in expected.items()):
        raise ValueError(f"OOF training/test partition or source disagrees with the frozen fold: {fold}/{seed}")
    return ev.keyed_scores(path, keys), dict(logits=note["sha"], weights=note["weights_sha"],
                                              fit_keys=fit_hash, held_keys=held_hash)


def metrics(mask, data, source, tuned, judge):
    sizes = np.diff(data["off"])
    keep = np.repeat(mask, sizes)
    off = np.r_[0, np.cumsum(sizes[mask])]
    raw = {k:v[keep] for k,v in source.items()}
    scored = {k:v[keep] for k,v in tuned.items()}
    if not all(np.isfinite(v).all() for v in scored.values()):
        raise ValueError("An OOF forecast is missing within the reported fold")
    pre = study.raw_model(raw, "last", "pool", off)
    post = ((ev.standardized(scored[42], off) + ev.standardized(scored[666], off)) * .5).astype("f4")
    joined = adaptation.neural_score(raw, scored, off)
    f, i, y = (data[k][keep] for k in ("f", "i", "y"))
    baseline, candidate, finetuned = (ev.assess(score, f, i, y, judge) for score in (pre, joined, post))
    paired = ev.compare(candidate, baseline, y)
    return dict(feeds=len(off)-1, candidates=len(f), source=baseline["summary"]["ndcg"],
                source_and_oof=candidate["summary"]["ndcg"], oof_only=finetuned["summary"]["ndcg"],
                **{k:paired[k] for k in ("delta", "top1_helped", "top1_hurt", "top1_changed", "feeds_helped", "feeds_hurt")})


def evaluate(folds):
    registry = roster.load_roster()
    with np.load(ev.DATA) as p:
        data = dict(p)
    keys, off = seed_pool.canonical("val")
    np.testing.assert_array_equal(registry.feed, data["f"][off[:-1]])
    raw_path = forecast.forecast_path("val", 200)
    raw_card = json.loads(raw_path.with_suffix(".json").read_text())
    stored = json.loads((collect.HERE / "results-200.json").read_text())["input_sha"]
    if ev.sha(raw_path) != stored or raw_card["sha256"] != stored:
        raise ValueError("The source-only forecast differs from the step-200 validation archive")
    raw = pl.read_parquet(raw_path, columns=[*ev.KEY, "last42", "last666"])
    if not raw.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError("Raw train-only source has different candidate keys")
    source = {k:raw[k].to_numpy() for k in ("last42", "last666")}
    members = {s:ev.sha(collect.frame(s, 200)) for s in collect.SEEDS}
    if any(raw_card["config"]["sources"][str(s)][-1] != sha for s,sha in members.items()):
        raise ValueError("Wrong instantaneous source checkpoint")
    inputs_sha = ev.sha(run.HERE / "inputs-val.json")
    tuned = {s:np.full(len(keys), np.nan, dtype="f4") for s in collect.SEEDS}
    judge = ev.official_scorer()
    per_fold, receipts = {}, {}
    fixed = json.loads(roster.FILE.read_text())
    for fold in folds:
        mask = registry.fold == fold
        keep = np.repeat(mask, np.diff(off))
        held_keys = keys.filter(pl.Series(keep))
        published = fixed["folds"][fold]
        if (mask.sum(), len(held_keys), roster.digest(registry.feed[mask]), 0) != (
                published["held_feeds"], published["held_candidates"], published["held_feed_sha256"], published["known_buyer_overlap"]):
            raise ValueError("Frozen fold size, identities or buyer purge differ")
        receipts[fold] = {}
        for s in collect.SEEDS:
            vals, receipts[fold][s] = held_forecast(fold, s, registry, held_keys, len(held_keys), members[s], inputs_sha)
            tuned[s][keep] = vals
        per_fold[fold] = metrics(mask, data, source, tuned, judge)
    if not per_fold:
        raise ValueError("No complete seed pairs available")
    combined = metrics(np.isin(registry.fold, folds), data, source, tuned, judge)
    for key in ("feeds", "candidates", "top1_helped", "top1_hurt", "top1_changed", "feeds_helped", "feeds_hurt"):
        if combined[key] != sum(v[key] for v in per_fold.values()):
            raise ValueError("Fold aggregation counted a menu twice")
    for key in ("source", "oof_only", "source_and_oof", "delta"):
        avg = sum(v["feeds"] * v[key] for v in per_fold.values()) / combined["feeds"]
        np.testing.assert_allclose(avg, combined[key], atol=1e-12, rtol=0)
    report = dict(folds_completed=folds, complete=len(folds)==5, full_roster_feeds=len(registry.feed),
                  roster_sha=ev.sha(roster.FILE), val_sha=ev.DATA_SHA, source_forecast_sha=stored,
                  source_weight_sha=members, fine_tune_features_sha=inputs_sha, ft_receipts=receipts,
                  graph_oof_share=.5, chronological_holdout=False, by_fold=per_fold, combined=combined)
    ev.write_report(DEST, report)
    print(json.dumps(dict(folds_completed=folds, combined=combined)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follow", action="store_true", help="Update when a pair of held forecasts is ready, through all five folds")
    args = parser.parse_args()
    torch.set_num_threads(1)
    last = []
    while True:
        available = ready()
        if available and available != last:
            evaluate(available)
            last = available
        if not args.follow or len(available) == 5:
            if not available:
                print("No complete buyer-held seed pairs yet.", flush=True)
            break
        time.sleep(20)
