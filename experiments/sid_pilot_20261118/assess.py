"""Compare semantic vs frequency-matched random codes; independently verify competition coverage."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
if (HERE / "pilot_assess.py").is_file():
    import pilot_assess as pilot
else:
    sys.path.insert(0, str(HERE.parents[1]))
    from experiments.leader_pilots_20261118 import assess as pilot
from compare import KEYS, SEEDS, checked_scores, digest, independent_ensemble, ordinal
from evaluate import ranking_metrics, write_submission
from joint_analysis import paired_statistics

ARMS = ("control", "random", "semantic")
SUBMISSION = "submission-sid-semantic.parquet"
METRICS = ("ndcg", "ndcg_at_10", "ndcg_at_30")
CONTRASTS = {
    "primary_semantic_vs_random": ("semantic", "random"),
    "semantic_vs_control": ("semantic", "control"),
    "random_vs_control": ("random", "control"),
    "deployment_semantic_vs_r02": ("deployment_semantic", "r02"),
    "deployment_random_vs_r02": ("deployment_random", "r02"),
    "deployment_semantic_vs_random": ("deployment_semantic", "deployment_random"),
    "deployment_semantic_vs_control": ("deployment_semantic", "deployment_control"),
    "deployment_control_vs_r02": ("deployment_control", "r02"),
}


def paths(args):
    return {"control":args.control, "random":args.runs/"random", "semantic":args.runs/"semantic"}


def per_feed_cutoffs(expected, ranks, groups):
    feed = expected["feed_id"].to_numpy()
    y = expected["target"].to_numpy()
    ids,starts,n = np.unique(feed,return_index=True,return_counts=True)
    np.testing.assert_array_equal(ids,groups["feed_id"].to_numpy())
    # All exported model scores are unique 1-based ascending ordinal ranks within each request.
    places = np.repeat(n,n)-ranks.astype(np.int64)
    if np.any(places<0) or np.any(places>=np.repeat(n,n)):
        raise ValueError("Expected ordinal scores inside each feed")
    disc = 1./np.log2(np.arange(n.max())+2)
    ideal = np.r_[0.,np.cumsum(disc)]
    positives = np.add.reduceat(y,starts).astype(np.int64)
    gain = y*disc[places]
    values = {"ndcg":pilot.metrics_for(groups,expected,ranks)}
    for cut in (10,30):
        top = np.add.reduceat(gain*(places<cut),starts)
        denom = ideal[np.minimum(positives,cut)]
        values[f"ndcg_at_{cut}"] = np.divide(top,denom,out=np.ones_like(top),where=denom>0)
    for _,flag,_ in pilot.SPLITS:
        rowmask = expected["tuning"].to_numpy()==flag
        feedmask = groups["tuning"].to_numpy()==flag
        official = ranking_metrics(feed[rowmask],y[rowmask],ranks[rowmask])
        for k in METRICS:
            np.testing.assert_allclose(np.mean(values[k][feedmask]),official[k],rtol=0,atol=1e-12)
    return values


def validation(args):
    expected,meta = pilot.raw_validation(args.metadata)
    originals = [pilot.checked_validation(args.main/f"seed-{s}"/pilot.VALIDATION,expected) for s in SEEDS]
    old = pilot.checked_validation(args.main/"ensemble-validation.parquet",expected)
    scores = {"r02":pilot.check_original_ensemble(originals,old)}
    inputs = {}
    parameters = {}
    feed,item = (expected[k].to_numpy() for k in KEYS)
    for name,folder in paths(args).items():
        run = json.loads((folder/"run.json").read_text())
        if run["state"]!="completed" or run["config"]["seed"]!=666:
            raise ValueError(f"Expected completed single seed 666 for {name}")
        frame = pilot.checked_validation(folder/pilot.VALIDATION,expected)
        scores[name] = ordinal(feed,item,frame["score"].to_numpy())
        scores[f"deployment_{name}"] = independent_ensemble([frame,*originals[1:]])
        parameters[name] = run.get("parameters")
        inputs[name] = {"selected_epoch":run["selected_epoch"],"parameters":parameters[name],"seed":666,
                        "sha256":{k:digest(folder/k) for k in ("run.json",pilot.VALIDATION,pilot.TEST)}}
    if parameters["semantic"] != parameters["random"]:
        raise ValueError("Semantic and random arms report different parameter counts")
    per = meta
    for name,ranks in scores.items():
        metrics = per_feed_cutoffs(expected,ranks,meta)
        per = per.with_columns([pl.Series(f"{name}_{m}",v) for m,v in metrics.items()])
    return per,inputs


def comparisons(per):
    summaries = {}
    for label,(candidate,base) in CONTRASTS.items():
        summaries[label] = {}
        for split,flag,_ in pilot.SPLITS:
            part = per.filter(pl.col("tuning")==flag)
            users = part["user_cluster"].to_numpy()
            by_metric = {}
            for metric in METRICS:
                a,b = (part[f"{name}_{metric}"].to_numpy() for name in (candidate,base))
                record = {"baseline":float(b.mean()),"candidate":float(a.mean()),"delta":float(np.mean(a-b))}
                if metric=="ndcg":
                    record.update(paired_statistics(a-b,users))
                by_metric[metric] = record
            summaries[label][split] = by_metric
    return summaries


def decision(summaries):
    checks = {}
    for label in ("primary_semantic_vs_random","deployment_semantic_vs_r02"):
        full = [summaries[label][split]["ndcg"] for split,_,_ in pilot.SPLITS]
        checks[label] = {"positive_both":all(r["delta"]>0 for r in full),
                         "ci95_lower_positive_both":all(r["ci95"][0]>0 for r in full),
                         "max_two_sided_signflip_p":max(r["p_signflip_two_sided"] for r in full)}
    checks["eligible"] = all(b["positive_both"] and b["ci95_lower_positive_both"] for b in checks.values())
    return checks


def test_set(args,eligible,stage):
    template = pl.read_parquet(args.template,columns=KEYS)
    if (not all(template.schema[k].is_integer() for k in KEYS) or any(template.null_count().row(0))
            or len(template)!=2904806 or template["feed_id"].n_unique()!=28595
            or template.select(pl.struct(KEYS).n_unique()).item()!=len(template)):
        raise ValueError("Incomplete or invalid official test template")
    keys = template.with_columns(pl.col(KEYS).cast(pl.Int64)).sort(KEYS)
    originals = [checked_scores(args.main/f"seed-{s}"/pilot.TEST,keys) for s in SEEDS]
    pilot.check_original_ensemble(originals,checked_scores(args.main/"submission-ensemble.parquet",keys))
    for name,folder in paths(args).items():
        frame = checked_scores(folder/pilot.TEST,keys)
        if name=="semantic" and eligible:
            result = keys.with_columns(pl.Series("score",independent_ensemble([frame,*originals[1:]])))
            write_submission(result,args.template,stage/SUBMISSION)
    return {"rows":len(keys),"feeds":keys["feed_id"].n_unique(),
            "selected_submission_sha256":digest(stage/SUBMISSION) if eligible else None}


def compare_report(a,b,key="report"):
    if isinstance(a,dict) and isinstance(b,dict):
        if a.keys()!=b.keys():
            raise ValueError(f"{key}: fields differ")
        for k in a:
            compare_report(a[k],b[k],f"{key}.{k}")
    elif isinstance(a,list) and isinstance(b,list):
        if len(a)!=len(b):
            raise ValueError(f"{key}: different lengths")
        for i,(x,y) in enumerate(zip(a,b)):
            compare_report(x,y,f"{key}.{i}")
    elif (type(a) is float or type(b) is float) and isinstance(a,(int,float)) and isinstance(b,(int,float)):
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-10,err_msg=key)
    elif type(a) is not type(b) or a!=b:
        raise ValueError(f"{key}: {a!r} and {b!r} differ")


def verify_replay(stage,remote):
    reports = []
    for folder in (stage,remote):
        r = json.loads((folder/"report.json").read_text())
        candidate = folder/SUBMISSION
        if candidate.exists() != (r["selected"]=="semantic"):
            raise ValueError("Submission presence differs from recorded decision")
        encoded_sha = r["test"].pop("selected_submission_sha256")
        if encoded_sha != (digest(candidate) if candidate.exists() else None):
            raise ValueError(f"Submission bytes differ from the producer's recorded hash in {folder}")
        reports.append(r)
    compare_report(*reports)
    a,b = [pl.read_parquet(folder/"per_feed.parquet").sort("feed_id") for folder in (stage,remote)]
    if a.schema!=b.schema or len(a)!=len(b) or b["feed_id"].n_unique()!=6880:
        raise ValueError("Replay per-feed schema or coverage differs")
    for k,t in a.schema.items():
        if t.is_float():
            np.testing.assert_allclose(a[k],b[k],rtol=0,atol=1e-10,equal_nan=False,err_msg=k)
        elif not a[k].equals(b[k]):
            raise ValueError(f"Replay mismatch: {k}")
    if (stage/SUBMISSION).exists():
        expected = checked_scores(stage/SUBMISSION)
        other = checked_scores(remote/SUBMISSION,expected)
        if not expected["score"].equals(other["score"]):
            raise ValueError("Replay differs in test scores by key")


def assess(args):
    per,inputs = validation(args)
    results = comparisons(per)
    rule = decision(results)
    selected = "semantic" if rule["eligible"] else None
    args.output.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=args.output) as tmp:
        stage = Path(tmp)
        test = test_set(args,rule["eligible"],stage)
        per.write_parquet(stage/"per_feed.parquet",compression="zstd")
        report = {"state":"completed","selected":selected,"selected_file":SUBMISSION if selected else None,
                  "comparisons":results,"decision":rule,"inputs":inputs,"test":test,
                  "r02_hashes":{k:digest(args.main/k) for k in ("ensemble-validation.parquet","submission-ensemble.parquet")},
                  "metadata":{"template_sha256":digest(args.template),"evaluator_sha256":digest(Path(__file__)),
                              "chronology":"Official val targets and flags checked against timestamps and keys; both slices reused",
                              "inference":"Full NDCG: 5000 user-cluster bootstrap draws, 19999 two-sided sign flips, seed 666. @10/@30 are descriptive.",
                              "selection":"Fixed semantic arm; positive effect and strictly positive marginal 95% lower bound on tune and late for both primary versus random and semantic deployment versus r02. Grades and comparisons do not select seeds or weights."}}
        (stage/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        if args.verify_remote:
            verify_replay(stage,args.verify_remote)
        if selected:
            os.replace(stage/SUBMISSION,args.output/SUBMISSION)
        else:
            (args.output/SUBMISSION).unlink(missing_ok=True)
        for name in ("per_feed.parquet","report.json"):
            os.replace(stage/name,args.output/name)
    print(json.dumps({"state":"completed","verified_remote":bool(args.verify_remote),"selected":selected,
                      "decision":rule}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("main","control","runs","template","metadata","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--verify-remote",type=Path,help="Compare the replay and keyed export to this downloaded assessment before publishing")
    assess(parser.parse_args())
