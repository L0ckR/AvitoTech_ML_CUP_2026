"""Verify a saved fold or pooled forecast and compare its test rankings to the scored SWA512."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from evaluate import write_submission
from neural_prepare import write_json
from ..full_graph import peers, pool, segments
from ..swing.measure import offsets
from ..swing.replacement import INCUMBENT
from .composition import substitution_rules


def run(args):
    if args.variant:
        path, _, source = peers.fold_member(args.run, args.variant, "test")
        receipt = json.loads(path.with_suffix(".json").read_text())
        val_sha = source["val_sha"]
        checked = {"matching_validation_sha":receipt["matching_oof"], "sha256":receipt["score_sha"]}
    else:
        path = args.run/"test.parquet"
        receipt = json.loads(path.with_suffix(".json").read_text())
        recipe = json.loads((args.run/"recipe.json").read_text())
        val_sha = pool.digest(args.run/"val.parquet")
        if receipt["model_sha256"]!=recipe["model_sha"] or val_sha!=recipe["val_sha"]:
            raise ValueError("Ensemble test and validation forecasts use different recipes")
        checked = {"matching_validation_sha":receipt["matching_val_sha"], "sha256":receipt["prediction_sha256"]}
    check = segments.check_test(path, args.raw, checked, val_sha)
    frame = pool.join_exact(pl.read_parquet(path).sort(pool.KEYS),INCUMBENT,"score","incumbent")
    f, items = [frame[k].to_numpy() for k in pool.KEYS]
    start, size = offsets(f)
    ranks = {}
    ties = {}
    for col in ("score","incumbent"):
        scores = frame[col].to_numpy()
        order = np.lexsort((items,-scores,f))
        relative = np.arange(len(f))-np.repeat(start,size)
        ranks[col] = np.empty(len(f), np.int32)
        ranks[col][order] = relative
        ties[col] = int(np.count_nonzero((f[order][1:]==f[order][:-1]) & (scores[order][1:]==scores[order][:-1])))
    difference = (ranks["score"] - ranks["incumbent"]).astype("f8")
    rho = 1 - 6*np.add.reduceat(difference**2,start) / (size.astype("f8")*(size.astype("f8")**2-1))
    overlap = np.add.reduceat((ranks["score"]<10) & (ranks["incumbent"]<10),start) / np.minimum(size,10)
    top_change = int(np.count_nonzero((ranks["score"]==0) & (ranks["incumbent"]!=0)))
    if top_change!=check["first_change"] or np.any(np.abs(rho)>1+1e-10):
        raise ValueError("Top-one or rank agreement disagrees with the independent check")
    report = dict(path=str(path), val_sha=val_sha, test=check, average_feed_spearman=float(rho.mean()),
                  average_top10_overlap=float(overlap.mean()), repeated_scores_within_feeds=ties,
                  leaderboard_score=None)
    if args.rule:
        evaluation = json.loads(args.composition.read_text())
        if evaluation["prediction_sha"] != val_sha or args.rule not in evaluation["whole_feed_replacement"]["both"]:
            raise ValueError("Whole-feed rule lacks matching validation measurements")
        test = segments.segments("test")
        replace = substitution_rules(test)[args.rule]
        if not np.array_equal(f[start],test["feed_id"].to_numpy()) or int(replace.sum()) != evaluation["test_switches"][args.rule]:
            raise ValueError("Whole-feed test roster differs from the validated rule")
        scores = np.where(np.repeat(replace,size),frame["score"].to_numpy(),frame["incumbent"].to_numpy())
        dest = args.run / f"submission-{args.rule}.parquet"
        tmp = dest.with_suffix(".partial")
        write_submission(frame.select(pool.KEYS).with_columns(pl.Series("score",scores)),args.raw/"sample_submission.parquet",tmp)
        tmp.replace(dest)
        saved = pl.read_parquet(dest).sort(pool.KEYS)
        if not saved.select(pool.KEYS).equals(frame.select(pool.KEYS)) or not np.array_equal(saved["score"].to_numpy(),scores):
            raise ValueError("Saved scores differ from the selected model on a whole slate")
        report["substitution"] = dict(rule=args.rule, switched=int(replace.sum()),path=str(dest),sha=pool.digest(dest),
                                      composition_sha=pool.digest(args.composition), public_ndcg=None)
    write_json(args.output,report)
    print(check["candidate_sha"], check["rows"], top_change, report["average_feed_spearman"], flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--variant", choices=peers.FOLD_VARIANTS)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--raw", type=Path, default=Path(".cache/target040/raw/competition"))
    p.add_argument("--rule", choices=("at_least_50","at_least_50_and_most_seen"))
    p.add_argument("--composition", type=Path)
    args = p.parse_args()
    if bool(args.rule) != bool(args.composition):
        p.error("Supply the rule together with its measured composition report")
    run(args)
