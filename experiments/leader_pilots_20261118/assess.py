"""Evaluate both pilot arms against their matched control and the released rank ensemble."""
import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

# The Kaggle bundle puts all three modules next to this file.
if not Path(__file__).with_name("compare.py").is_file():
    project = Path(__file__).resolve().parents[2]
    sys.path.extend(str(project / path) for path in (
        "experiments/neural_fulltrain_20261117", "experiments/neural_hypotheses_20261117", "."))
from compare import KEYS, SEEDS, checked_scores, digest, independent_ensemble, ordinal, per_feed_ndcg
from evaluate import write_submission
from joint_analysis import holm, paired_statistics

ARMS = ("control", "tail", "history")
TREATMENTS = ARMS[1:]
VALIDATION = "validation_predictions.parquet"
TEST = "submission.parquet"
CANDIDATE = "submission-leader-pilot.parquet"
SPLITS = (("tuning", True, 2069), ("late", False, 4811))


def raw_validation(path):
    files = sorted(path.glob("*.parquet"))
    if not files and (path / "impressions").is_dir():
        files = sorted((path / "impressions").glob("*.parquet"))
    if not files:
        raise ValueError(f"No raw validation impression shards in {path}")
    raw = (pl.scan_parquet(files).filter(pl.col("timestamp") > 1790110848)
           .select("feed_id", "timestamp", "user_id", "item_id", "target").collect(engine="streaming")
           .with_columns(pl.col("feed_id").cast(pl.Int64), (pl.col("timestamp") <= 1790233728).alias("tuning")))
    meta = raw.select("feed_id","user_id","timestamp","tuning").sort("feed_id")
    if meta["feed_id"].n_unique() != 6880 or len(meta) != 6880 or any(meta.null_count().row(0)):
        raise ValueError("Unexpected or missing raw validation feed metadata")
    meta = meta.with_columns(pl.when(pl.col("user_id") > 0).then(pl.col("user_id").cast(pl.Int64))
                             .otherwise(-pl.col("feed_id") - 1).alias("user_cluster"))
    expected = (raw.select("feed_id","item_id","target","tuning").explode("item_id","target")
                .with_columns(pl.col("item_id").cast(pl.Int64),pl.col("target").cast(pl.Int8)).sort(KEYS))
    if (len(expected) != 662210 or expected.select(pl.struct(KEYS).n_unique()).item() != len(expected)
            or any(expected.null_count().row(0)) or not expected["target"].is_in([0,1]).all()):
        raise ValueError("Raw validation coverage or labels changed")
    for _,flag,count in SPLITS:
        if len(meta.filter(pl.col("tuning") == flag)) != count:
            raise ValueError("Raw chronological split size changed")
    return expected,meta


def metrics_for(meta, reference, scores):
    feed, target = (reference[k].to_numpy() for k in ("feed_id","target"))
    ids, values = per_feed_ndcg(feed,target,scores)
    if not np.array_equal(ids,meta["feed_id"].to_numpy()):
        raise ValueError("Metric feed IDs differ from official metadata")
    return values


def checked_validation(path, expected):
    schema = pl.read_parquet_schema(path)
    if not schema["target"].is_integer() or schema["tuning"] != pl.Boolean:
        raise ValueError(f"Invalid validation target or chronological flag type in {path}")
    return checked_scores(path, expected, labels=True)


def record(part, baseline, experiment):
    a,b = (part[name].to_numpy() for name in (baseline,experiment))
    return {"baseline_ndcg":float(a.mean()), "candidate_ndcg":float(b.mean()),
            **paired_statistics(b-a,part["user_cluster"].to_numpy())}


def check_original_ensemble(frames, reference):
    combined = independent_ensemble(frames)
    if not np.array_equal(combined,reference["score"].to_numpy()):
        raise ValueError("Original r02 ensemble differs from an independent reconstruction")
    return combined


def validate_test(args, selected, stage):
    schema = pl.read_parquet_schema(args.template)
    if not all(schema[key].is_integer() for key in KEYS):
        raise ValueError("Test template keys must be integers")
    template = pl.read_parquet(args.template, columns=KEYS).with_columns(pl.col(KEYS).cast(pl.Int64)).sort(KEYS)
    if (len(template) != 2904806 or template["feed_id"].n_unique() != 28595
            or template.select(pl.struct(KEYS).n_unique()).item() != len(template)
            or any(template.null_count().row(0))):
        raise ValueError("Official test template coverage changed")
    official = checked_scores(args.main / "submission-ensemble.parquet", template)
    old = [checked_scores(args.main / f"seed-{seed}" / TEST, template) for seed in SEEDS]
    check_original_ensemble(old,official)
    for arm in ARMS:
        predictions = checked_scores(args.runs / arm / TEST, template)
        if arm == selected:
            scores = independent_ensemble([predictions,*old[1:]])
            ready = predictions.select(KEYS).with_columns(pl.Series("score",scores))
            write_submission(ready,args.template,stage / CANDIDATE)
    return {"rows":len(template),"feeds":template["feed_id"].n_unique(),
            "selected_submission_sha256":digest(stage/CANDIDATE) if selected else None}


def assess(args):
    expected, per = raw_validation(args.metadata)
    old = [checked_validation(args.main / f"seed-{seed}" / VALIDATION, expected) for seed in SEEDS]
    original = checked_validation(args.main / "ensemble-validation.parquet",expected)
    main_score = check_original_ensemble(old,original)
    feed,item = (expected[k].to_numpy() for k in KEYS)
    per = per.with_columns(pl.Series("r02",metrics_for(per,expected,main_score)))
    inputs = {}
    for arm in ARMS:
        run = args.runs/arm
        config = json.loads((run/"run.json").read_text())
        if config.get("state") != "completed" or config["config"]["seed"] != 666:
            raise ValueError(f"Expected completed matched seed 666 for {arm}")
        inputs[arm] = {"selected_epoch":config["selected_epoch"],
                       "files":{name:digest(run/name) for name in ("run.json",VALIDATION,TEST)}}
        frame = checked_validation(run/VALIDATION,expected)
        ranks = ordinal(feed,item,frame["score"].to_numpy())
        deployment = independent_ensemble([frame,*old[1:]])
        per = per.with_columns(pl.Series(arm,metrics_for(per,expected,ranks)),
                               pl.Series(f"deployment_{arm}",metrics_for(per,expected,deployment)))
    stats = {}
    for arm in TREATMENTS:
        primary, deployment = {}, {}
        for split,flag,_ in SPLITS:
            part = per.filter(pl.col("tuning")==flag)
            primary[split] = record(part,"control",arm)
            deployment[split] = record(part,"r02",f"deployment_{arm}")
        stats[arm] = {"primary":primary,"deployment":deployment}
    raw_p = [max(row["p_signflip_two_sided"] for row in stats[arm]["primary"].values()) for arm in TREATMENTS]
    eligible = []
    for arm,p_value,corrected in zip(TREATMENTS,raw_p,holm(raw_p)):
        treatment = stats[arm]
        positive = all(r["delta_ndcg"]>0 for r in treatment["primary"].values())
        primary_pass = bool(positive and corrected<=.05)
        deployment_positive = all(r["delta_ndcg"]>0 for r in treatment["deployment"].values())
        deployment_pass = all(r["ci95"][0]>0 for r in treatment["deployment"].values())
        treatment["decision"] = {"replication_p_max":p_value,"p_holm":float(corrected),
                                 "primary_positive_both":positive,"primary_gate":primary_pass,
                                 "deployment_positive_both":deployment_positive,
                                 "deployment_lower_ci_positive_both":deployment_pass,
                                 "eligible":bool(primary_pass and deployment_positive and deployment_pass)}
        if treatment["decision"]["eligible"]:
            eligible.append(arm)
    # If tuning deployment NDCGs coincide, the declared treatment order resolves the tie.
    selected = max(eligible,key=lambda arm:stats[arm]["deployment"]["tuning"]["candidate_ndcg"], default=None)
    args.output.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=args.output) as scratch:
        stage = Path(scratch)
        test = validate_test(args,selected,stage)
        per.write_parquet(stage/"per_feed.parquet",compression="zstd")
        report = {"state":"completed","selected":selected,"selected_file":CANDIDATE if selected else None,
                  "arms":stats,"inputs":inputs,"test":test,
                  "reference_sha256":{"validation":digest(args.main/"ensemble-validation.parquet"),
                                      "test":digest(args.main/"submission-ensemble.parquet"),"template":digest(args.template)},
                  "control":"Single pilot seed 666 with candidate ranks ordered by score and then ascending item ID",
                  "deployment":"Replace original seed 666, retaining seeds 42 and 2026; equal within-feed rank ensemble",
                  "statistics":{"bootstrap_draws":5000,"sign_flips":19999,"unit":"user cluster","seed":666,
                                "adjustment":"Holm on max(tuning p,late p) across both two-sided primary comparisons",
                                "selection":"Highest deployment tuning NDCG among arms passing the primary and deployment criteria",
                                "limitation":"Epoch selection used tuning; both chronological evaluation slices have been reused."}}
        (stage/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        if selected:
            os.replace(stage/CANDIDATE,args.output/CANDIDATE)
        else:
            (args.output/CANDIDATE).unlink(missing_ok=True)
        for name in ("per_feed.parquet","report.json"):
            os.replace(stage/name,args.output/name)
    print(json.dumps({"state":"completed","selected":selected,"decisions":{a:stats[a]["decision"] for a in TREATMENTS}}),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("main","runs","template","output","metadata"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    assess(parser.parse_args())
