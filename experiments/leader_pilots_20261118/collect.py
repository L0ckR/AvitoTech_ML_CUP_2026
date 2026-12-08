"""Verify the downloaded leader pilots and publish their preregistered comparisons locally."""
import argparse
import ast
import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import polars as pl

import assess
from compare import KEYS, checked_scores, digest, independent_ensemble
from evaluate import ranking_metrics, write_submission

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TEMP = Path("/tmp/avito-fulltrain")
CONTROL = "submission-control-pilot.parquet"
CONTROL_PROTOCOL = "e72ea27ee93b4a23a49bc00b9bb213aaab1a8176a08839d2e90f37fd001a7e08"
COUNTS = {"parts":64,"feeds":393910,"candidates":30867220}
FLOAT_TOL = 1e-10


def read(path):
    return json.loads(path.read_text())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def equal(left, right, name):
    if isinstance(left,dict) and isinstance(right,dict):
        check(left.keys()==right.keys(),f"{name}: fields differ")
        for k in left:
            equal(left[k],right[k],f"{name}.{k}")
    elif isinstance(left,list) and isinstance(right,list):
        check(len(left)==len(right),f"{name}: lengths differ")
        for i,(a,b) in enumerate(zip(left,right)):
            equal(a,b,f"{name}[{i}]")
    elif type(left) is float or type(right) is float:
        check(isinstance(left,(int,float)) and isinstance(right,(int,float)) and
              np.isclose(left,right,rtol=0,atol=FLOAT_TOL),f"{name}: {left!r} differs from {right!r}")
    else:
        check(type(left) is type(right) and left==right,f"{name}: {left!r} differs from {right!r}")


def source_verification(args):
    stage, = [row for row in read(HERE/"execution.json")["stages"]
              if row["id"]=="locker222/avito-leader-pilots-20261118"]
    package_hash = digest(args.bundle)
    equal(package_hash,stage["script_sha256"],"launched run.py hash")
    first = ast.parse(args.bundle.read_text()).body[0]
    check(isinstance(first,ast.Assign) and len(first.targets)==1 and isinstance(first.targets[0],ast.Name)
          and first.targets[0].id=="sources","Unexpected packaged source dictionary")
    files = ast.literal_eval(first.value)
    local = {k:ROOT/k for k in ("neural_prepare.py","neural_stream.py","neural_data.py","neural_train.py",
              "neural_model.py","features.py","item_priors.py","evaluate.py","kaggle_neural.py")}
    local.update({k:HERE/k for k in ("assess.py","continue_train.py","history_aux.py","kaggle_job.py","protocol.json")})
    local.update({"compare.py":HERE.parent/"neural_fulltrain_20261117/compare.py",
                  "joint_analysis.py":HERE.parent/"neural_hypotheses_20261117/joint_analysis.py"})
    check(files.keys()==local.keys(),"Unexpected set of source files")
    expected = {k:hashlib.sha256(v.encode()).hexdigest() for k,v in files.items()}
    equal(expected,read(args.download/"source-hashes.json"),"remote sources")
    equal(expected,{k:digest(path) for k,path in local.items()},"local sources")
    equal(expected["protocol.json"],digest(args.download/"protocol.json"),"downloaded primary protocol")
    equal(CONTROL_PROTOCOL,digest(HERE/"control-comparison-protocol.json"),"secondary protocol")
    return {"kernel":stage["id"],"launched_script_sha256":package_hash,
            "downloaded_manifest_sha256":digest(args.download/"source-hashes.json"),"source_hashes":expected}


def verify_training(args, provenance):
    trial = read(args.download/"pilot.json")
    check(trial["state"]==trial["phase"]=="completed","Remote pilot did not finish")
    equal(trial["source_campaign_sha256"],digest(args.main/"campaign.json"),"original campaign")
    audit = trial["audit"]
    check(audit["state"]=="passed" and audit["keys"]==["feed_id","item_id","pos"],"Production key audit failed")
    equal({k:audit[k] for k in COUNTS},COUNTS,"production audit coverage")
    anchor = digest(args.main/"seed-666/pretrained.pt")
    expected_split = {"fit_feeds":7543,"tune_feeds":2069,"late_feeds":4811,"fit_end":1790110848,"tune_end":1790233728}
    expected_cfg = {"epochs":8,"schedule_epochs":20,"patience":9,"seed":666,"batch_size":64,
                    "learning_rate":.0001,"device":"cuda","loss":"listnet"}
    products, common = {},None
    for arm in assess.ARMS:
        prod = args.download/"production"/arm
        run = args.download/"runs"/arm
        p = read(prod/"production.json")
        cfg = read(run/"run.json")
        equal(p["arm"],arm,"production arm")
        for k,v in (("counts",COUNTS),("feeds",COUNTS["feeds"]),("source_checkpoint_sha256",anchor)):
            equal(p[k],v,f"{arm}.{k}")
        paired = {k:p[k] for k in ("initial_rng","final_rng","steps")}
        check(all(re.fullmatch(r"[0-9a-f]{64}",p[k]) for k in ("initial_rng","final_rng")) and
              p["initial_rng"]!=p["final_rng"],"Invalid production RNG trace")
        check(p["steps"] >= (COUNTS["feeds"]+63)//64 and p["steps"] < (COUNTS["feeds"]+63)//64+64,
              "Step count inconsistent with per-shard batches")
        if common is None:
            common = paired
        equal(common,paired,f"{arm}.paired production stream")
        skipped = p["skipped_scaler_steps"]
        check(type(skipped) is int and 0<=skipped<p["steps"],f"Invalid AMP skip count: {arm}")
        check(np.isfinite(p["listnet"]) and len(p["absolute_bias"])==9 and np.isfinite(p["absolute_bias"]).all(),
              f"Invalid main production loss/head: {arm}")
        if arm=="tail":
            check(len(p["tail_bias"])==4 and np.isfinite(p["tail_bias"]).all(),"Invalid tail head")
        else:
            equal(p["tail_bias"],None,f"{arm}.tail head")
        check(isinstance(p["auxiliary_targets"],int) and np.isfinite(p["auxiliary_loss"]) and
              (p["auxiliary_targets"]>0 if arm=="history" else p["auxiliary_targets"]==p["auxiliary_loss"]==0),
              f"Unexpected auxiliary supervision: {arm}")
        equal(cfg["state"],"completed",f"{arm}.fine-tune state")
        equal(cfg["initial_checkpoint_sha256"],digest(prod/"warm.pt"),f"{arm}.fine-tune warm checkpoint")
        cfg_hashes = {k:provenance["source_hashes"][k] for k in ("neural_train.py","neural_model.py","neural_data.py","evaluate.py")}
        equal(cfg["source_sha256"],cfg_hashes,f"{arm}.fine-tune code")
        equal({k:cfg["config"][k] for k in expected_cfg},expected_cfg,f"{arm}.config")
        equal({k:cfg["protocol"][k] for k in expected_split},expected_split,f"{arm}.split")
        equal([r["epoch"] for r in cfg["history"]],list(range(9)),f"{arm}.epoch coverage")
        best = max(cfg["history"],key=lambda r:r["tuning"]["ndcg"])
        equal(cfg["selected_epoch"],best["epoch"],f"{arm}.epoch selection")
        preds = checked_scores(run/assess.VALIDATION, labels=True)
        for label,flag in (("tuning",True),("holdout",False)):
            part = preds.filter(pl.col("tuning")==flag)
            actual = ranking_metrics(part["feed_id"],part["target"],part["score"])
            equal(cfg[label],actual,f"{arm}.{label}.recorded raw-logit metrics")
        products[arm] = {"production_report_sha256":digest(prod/"production.json"),"warm_sha256":cfg["initial_checkpoint_sha256"],
                         "randomized_model_sha256":digest(run/"model.pt"),"training_precision":cfg["training_precision"],
                         "skipped_scaler_steps":skipped,"applied_optimizer_steps":p["steps"]-skipped,
                         "listnet":p["listnet"],"tail_bias":p["tail_bias"],"auxiliary_targets":p["auxiliary_targets"],
                         "auxiliary_loss":p["auxiliary_loss"],"selected_epoch":cfg["selected_epoch"]}
    return {"audit":audit,"source_campaign_sha256":trial["source_campaign_sha256"],"source_checkpoint_sha256":anchor,
            "paired_stream":common,"arms":products,"amp_skips_equal":len({a["skipped_scaler_steps"] for a in products.values()})==1}


def per_feed_equal(local, remote):
    a,b = [pl.read_parquet(path).sort("feed_id") for path in (local,remote)]
    check(len(a)==len(b)==6880 and a["feed_id"].n_unique()==b["feed_id"].n_unique()==6880,"Unexpected per-feed coverage")
    check(a.schema==b.schema,"Per-feed schemas differ")
    for k,typ in a.schema.items():
        if typ.is_float():
            np.testing.assert_allclose(a[k].to_numpy(),b[k].to_numpy(),atol=FLOAT_TOL,rtol=0,equal_nan=False,err_msg=k)
        else:
            check(a[k].equals(b[k]),f"Per-feed metadata differs: {k}")
    return a


def same_submission(left,right):
    # Compare exact submitted float32 values by key. Compression, column order and row order may differ.
    a = checked_scores(left)
    b = checked_scores(right,a)
    check(a["score"].equals(b["score"]),"Candidate scores differ from local replay")


def secondary(per,args,stage):
    stats = {}
    for split,flag,_ in assess.SPLITS:
        part = per.filter(pl.col("tuning")==flag)
        stats[split] = assess.record(part,"r02","deployment_control")
    p = max(row["p_signflip_two_sided"] for row in stats.values())
    passes = p<=.05/3 and all(row["ci95"][0]>0 for row in stats.values())
    out = {"registered_protocol_sha256":CONTROL_PROTOCOL,"contrast":"deployment_control vs original r02",
           "slices":stats,"replication_max_p":p,"threshold":.05/3,"eligible":passes,
           "selected_file":CONTROL if passes else None,"submission_sha256":None}
    if passes:
        expected = checked_scores(args.main/"submission-ensemble.parquet")
        frames = [checked_scores(args.download/"runs/control"/assess.TEST,expected),
                  *[checked_scores(args.main/f"seed-{s}"/assess.TEST,expected) for s in (42,2026)]]
        ranks = independent_ensemble(frames)
        pred = expected.select(KEYS).with_columns(pl.Series("score",ranks))
        write_submission(pred,args.template,stage/CONTROL)
        out["submission_sha256"] = digest(stage/CONTROL)
    return out


def publish(stage,dest):
    if not dest.exists() or not any(dest.iterdir()):
        os.replace(stage,dest)
        return
    # A second successful verification is idempotent. Do not overwrite a different release.
    equal(read(stage/"report.json"),read(dest/"report.json"),"existing published report")
    per_feed_equal(stage/"per_feed.parquet",dest/"per_feed.parquet")
    for name in (assess.CANDIDATE,CONTROL):
        equal((dest/name).exists(),(stage/name).exists(),f"existing {name}")
        if (stage/name).exists():
            same_submission(stage/name,dest/name)


def collect(args):
    provenance = source_verification(args)
    training = verify_training(args,provenance)
    remote = args.download/"comparison"
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as work:
        stage = Path(work)/"release"
        assess.assess(SimpleNamespace(runs=args.download/"runs",output=stage,main=args.main,metadata=args.metadata,template=args.template))
        local = read(stage/"report.json")
        downloaded = read(remote/"report.json")
        # Each producer's byte hash must match its own file. Equivalence between producers is semantic.
        selected = local["selected"]
        equal(local["selected_file"],downloaded["selected_file"],"primary selection")
        for label,report,folder in (("local",local,stage),("remote",downloaded,remote)):
            f = folder/assess.CANDIDATE
            equal(f.exists(),selected is not None,f"{label} submission presence")
            equal(report["test"]["selected_submission_sha256"],digest(f) if selected else None,f"{label} submission digest")
        if selected:
            same_submission(stage/assess.CANDIDATE,remote/assess.CANDIDATE)
        remote_digest = downloaded["test"].pop("selected_submission_sha256")
        local_digest = local["test"].pop("selected_submission_sha256")
        equal(local,downloaded,"independent assessment")
        local["test"]["selected_submission_sha256"] = local_digest
        per = per_feed_equal(stage/"per_feed.parquet",remote/"per_feed.parquet")
        control = secondary(per,args,stage)
        local["verification"] = {"provenance":provenance,"training":training,"remote_primary_report_sha256":digest(remote/"report.json"),
                                 "remote_primary_submission_sha256":remote_digest,
                                 "per_feed_comparison":{"feeds":len(per),"absolute_tolerance":FLOAT_TOL},
                                 "collector_sha256":digest(Path(__file__)),"local_replay":"passed"}
        local["secondary_control"] = control
        (stage/"report.json").write_text(json.dumps(local,indent=2,allow_nan=False)+"\n")
        publish(stage,args.output)
    summary = {"state":"verified","output":str(args.output),
               "primary":{"selected":local["selected_file"],"arms":{k:v["decision"] for k,v in local["arms"].items()}},
               "secondary_control":{"selected":control["selected_file"],"sha256":control["submission_sha256"],
                                    "deltas":{k:[v["delta_ndcg"],v["ci95"]] for k,v in control["slices"].items()},
                                    "replication_max_p":control["replication_max_p"]}}
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for flag,default in {"download":TEMP/"leader-results/leader-pilots","main":TEMP/"results/train-r02",
                         "bundle":TEMP/"leader-pilots/run.py","metadata":Path("/tmp/avito-model-plan/real_val/impressions"),
                         "template":Path("/tmp/avito-ml-cup-2026/neural-raw/test/sample_submission.parquet"),
                         "output":ROOT/"solution/leader-pilots-20261118"}.items():
        parser.add_argument("--"+flag,type=Path,default=default)
    collect(parser.parse_args())
