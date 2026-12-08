"""Read-only replay of a CUDA graph member's submission, in official template row order."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from ... import continue_graph as graph, graph_pool, pair
from .... import evaluate as ev, train


HERE = Path(__file__).resolve().parent
TEMPLATE_SHA = "7837aabc8084c244c30c3da6ed28fdd666fda5ea6ae19075c00bb4204de7b53c"


def read(path):
    return json.loads(path.read_text())


def label(step, member):
    if member == "pool":
        return f"graph-pool-42-666-{step}-source"
    if member not in ("42", "666"):
        raise ValueError("Expected the source CUDA pool, seed 42 or seed 666")
    return f"{graph.tag(int(member))}-{step}-source"


def checked_hash(path, expected):
    if ev.sha(path) != expected:
        raise ValueError(f"SHA mismatch for {path}")
    return expected


def member_file(seed, step, split, proof, checkpoint_sha):
    if (seed,step,split) == (42,80,"val"):
        path = pair.WORK/"real-val.parquet"
        paired = read(pair.HERE/"paired-results.json")
        record = {"source_sha":paired["checkpoint_sha"],"forecast_sha":paired["predictions"]["real"]}
    else:
        path = train.PRED/f"{graph.tag(seed)}-{step}-{split}.parquet"
        record = read(graph.job_for(seed)/f"{step}-{split}-source.json")
    if record != proof or proof["source_sha"] != checkpoint_sha:
        raise ValueError(f"CUDA graph forecast is not bound to seed {seed}, horizon {step} and split {split}")
    checked_hash(path,record["forecast_sha"])
    return path


def standardized(values, offsets):
    """Compute population-SD z scores in float64, retaining zero in flat slates."""
    x = values.astype("f8",copy=False)
    sizes = np.diff(offsets)
    mean = np.add.reduceat(x,offsets[:-1]) / sizes
    centered = x - np.repeat(mean,sizes)
    sd = np.sqrt(np.add.reduceat(centered*centered,offsets[:-1]) / sizes)
    return centered / np.repeat(np.where(sd==0.,1.,sd),sizes)


def raw_graph(step, member, report, release, canonical, offsets):
    name = label(step,member)
    if member != "pool":
        seed = int(member)
        info,_ = graph_pool.member(seed,step,graph.schedule())
        val = member_file(seed,step,"val",report["graph_provenance"],info["milestone_sha"])
        test = member_file(seed,step,"test",release["test_graph_provenance"],info["milestone_sha"])
        if (val != Path(report["input_file"]) or report["input_sha256"] != report["graph_provenance"]["forecast_sha"]
                or release["model_sha256"] != release["test_graph_provenance"]["forecast_sha"]):
            raise ValueError("Selected single-seed raw forecast differs from the registered val or test input")
        return ev.keyed_scores(test,canonical),{member:info["milestone_sha"]},{member:release["model_sha256"]}

    lineage = graph_pool.evidence(step)
    val, test = report["pool_provenance"], release["test_pool_provenance"]
    cal_file = pair.HERE/f"{name}-calibration.json"
    checked_hash(cal_file,report["calibration_record_sha"])
    cal = read(cal_file)
    if (cal["provenance"] != val or cal["selected_weight"] != report["selected_weight"] or
            cal["parent_sha"] != ev.PARENT_SHA or cal["val_data_sha"] != ev.DATA_SHA):
        raise ValueError("Pool differs from its frozen calibration record")
    for proof, split in ((val,"val"),(test,"test")):
        if (proof["split"] != split or proof["variant"] != "source" or
                proof["model_lineage"] != lineage or set(proof["forecasts"]) != {"42","666"}):
            raise ValueError("Pool source weights, splits, or seed roster changed")
        checked_hash(graph_pool.WORK/f"{name}-{split}.parquet",proof["pooled_sha"])
    if (Path(report["input_file"]) != graph_pool.WORK/f"{name}-val.parquet" or
            val["pooled_sha"] != report["input_sha256"] or test["pooled_sha"] != release["model_sha256"]):
        raise ValueError("Member report has a different pooled input")
    check_shas, test_shas, logits = {},{},[]
    for info in lineage["members"]:
        seed, ck = info["seed"],info["milestone_sha"]
        key = str(seed)
        member_file(seed,step,"val",val["forecasts"][key],ck)
        pred = member_file(seed,step,"test",test["forecasts"][key],ck)
        logits.append(standardized(ev.keyed_scores(pred,canonical),offsets))
        check_shas[key] = ck
        test_shas[key] = test["forecasts"][key]["forecast_sha"]
    pool = ((logits[0]+logits[1])*.5).astype("f4")
    archived = ev.keyed_scores(graph_pool.WORK/f"{name}-test.parquet",canonical)
    np.testing.assert_array_equal(pool.view("u4"),archived.view("u4"))
    return pool,check_shas,test_shas


def check_test(step, member, weight, release):
    """Verify the member-specific release; candidate registration is an additional receipt when present."""
    member = str(member)
    name = label(step,member)
    metrics_path = pair.HERE/f"{name}-metrics.json"
    report = read(metrics_path)
    file = Path(release["path"])
    if (report.get("release") != release or file.resolve() != (pair.HERE/f"submission-{name}.parquet").resolve()
            or report["selected_weight"] != weight or weight not in ev.GRID or not report["eligible"]
            or report["validation_sha256"] != ev.DATA_SHA or report["parent_sha256"] != ev.PARENT_SHA):
        raise ValueError("No matching member-specific CUDA graph release and weight")
    checked_hash(file,release["sha256"])
    winner_path = pair.HERE/f"candidate-{step}.json"
    registration = None
    if winner_path.is_file():
        point = read(winner_path)
        if point["step"] != step:
            raise ValueError("Different milestone in final registration")
        is_member = point["selected_on_calibration"] == member
        if is_member and (point["weight"] != weight or
                          ("release" in point and (not point["eligible"] or point["release"] != release))):
            raise ValueError("Final milestone registration differs from the member-specific file")
        registration = {"sha256":ev.sha(winner_path),"calibration_selected_member":is_member,
                        "eligible":point["eligible"],"registered_release":is_member and point.get("release")==release}
    parent_record = read(ev.kernel.HERE/"submission.json")
    public = read(ev.kernel.HERE/"public-result.json")
    if (release["parent_sha256"] != ev.PARENT_SHA or parent_record["sha256"] != ev.PARENT_SHA
            or public["local_sha256"] != ev.PARENT_SHA or public["downloaded_ods_sha256"] != ev.PARENT_SHA
            or public["status"] != "Success" or public["filename"] != parent_record["file"]
            or public["filename"] != report["parent_file"] or parent_record["template_sha256"] != TEMPLATE_SHA
            or release["sample_sha256"] != TEMPLATE_SHA):
        raise ValueError("The template or the public covisits parent differs from its registered bytes")
    checked_hash(ev.TEMPLATE,TEMPLATE_SHA)
    parent_file = ev.kernel.HERE/parent_record["file"]
    checked_hash(parent_file,ev.PARENT_SHA)
    template = pl.read_parquet(ev.TEMPLATE)
    keys = template.select(ev.KEY)
    actual, parent = (pl.read_parquet(path) for path in (file,parent_file))
    for frame in (actual,parent):
        if (frame.schema != template.schema or not frame.select(ev.KEY).equals(keys) or
                frame.schema["score"] != pl.Float32 or any(frame.null_count().row(0)) or
                not np.isfinite(frame["score"].to_numpy()).all()):
            raise ValueError("Submission or parent differs from sample schema, order or finite values")
    index = keys.with_row_index("_native").sort(ev.KEY)
    native = index["_native"].to_numpy()
    canonical = index.select(ev.KEY)
    group = canonical["feed_id"].to_numpy()
    offsets = np.r_[0,np.flatnonzero(group[:-1]!=group[1:])+1,len(group)]
    if (keys.is_duplicated().any() or len(keys) != release["rows"] or len(keys) != 2_904_806 or
            len(offsets)-1 != release["feeds"] or len(offsets)-1 != 28_595):
        raise ValueError("Incorrect official candidate and slate roster")
    raw, checkpoints, test_shas = raw_graph(step,member,report,release,canonical,offsets)
    base = parent["score"].to_numpy()[native]
    if weight == 0 or weight == 1:
        mixture = base if weight == 0 else raw
    else:
        mixture = ((1-weight)*standardized(base,offsets)+weight*standardized(raw,offsets)).astype("f4")
    expected = np.empty(len(keys),"f4")
    expected[native] = mixture
    np.testing.assert_array_equal(expected.view("u4"),actual["score"].to_numpy().view("u4"))
    return dict(step=step,member=member,weight=weight,rows=len(keys),feeds=len(offsets)-1,
                release_sha=release["sha256"],graph_forecast_sha=release["model_sha256"],
                checkpoint_sha=checkpoints,test_member_forecast_sha=test_shas,metrics_sha=ev.sha(metrics_path),
                template_sha=TEMPLATE_SHA,public_parent_sha=ev.PARENT_SHA,public_parent_ndcg=float(public["public_ndcg"]),
                final_registration=registration,official_schema_keys_and_order=True,
                float32_mismatches=0,pooled_float32_mismatches=0 if member=="pool" else None)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--step",type=int,required=True)
    cli.add_argument("--member",choices=("pool","42","666"),required=True)
    cli.add_argument("--save",action="store_true",help="Publish the small verification receipt beside this module")
    args=cli.parse_args()
    tag=label(args.step,args.member)
    card=read(pair.HERE/f"{tag}-metrics.json")
    result=check_test(args.step,args.member,card["selected_weight"],card["release"])
    if args.save:
        out=HERE/f"test-{args.step}-{args.member}-verified.json"
        if out.exists() and read(out) != result:
            raise ValueError(f"Existing verification differs at {out}")
        if not out.exists():
            ev.write_report(out,result)
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)
