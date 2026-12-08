"""Verify provenance of downloaded SID pilot arms, then replay the fixed evaluation locally."""
import argparse
import ast
import base64
import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import polars as pl

if __package__:
    from . import assess, package
else:
    import assess
    import package
from compare import checked_scores, digest
from evaluate import ranking_metrics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TEMP = Path("/tmp/avito-fulltrain")
SLUG = "locker222/avito-sid-prefix-pilot-20261118"
DEPENDENCIES = ["locker222/"+name+"/1" for name in (
    "avito-full-archive-20261117","avito-neural-full-prep-20261117","avito-neural-full-seeds-r02-20261117","avito-leader-pilots-20261118")]
COUNTS = {"parts":64,"feeds":393910,"candidates":30867220,"steps":6186}
SPLIT_COUNTS = {"fit":7543,"tuning":2069,"late":4811}
PINNED_CAMPAIGN = "5627de9da70aac5aa02e92738e56f2430f6eef34365ee72d3073c42e7e7a4f4b"
PINNED_CONTROL = "89bcf393e1ed7b79b6c346d17602e01592f9323e778c36d15e4e03a1b49e934c"


def read(path):
    return json.loads(path.read_text())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def same(left,right,label):
    assess.compare_report(left,right,label)


def read_constant(stmt,name):
    require(isinstance(stmt,ast.Assign) and len(stmt.targets)==1 and isinstance(stmt.targets[0],ast.Name)
            and stmt.targets[0].id==name,f"Missing {name!r} in launched package")
    return ast.literal_eval(stmt.value)


def verify_package(args):
    launch, = [s for s in read(HERE/"execution.json")["stages"] if s["id"]==SLUG]
    script_hash = digest(args.bundle)
    same(script_hash,launch["script_sha256"],"submitted run.py")
    manifest = read(args.bundle.parent/"kernel-metadata.json")
    same(manifest["id"],SLUG,"kernel id")
    same(manifest["kernel_sources"],DEPENDENCIES,"immutable input versions")
    require(manifest["code_file"]=="run.py" and manifest["enable_gpu"] and not manifest["enable_internet"],
            "Unexpected launch environment")
    body = ast.parse(args.bundle.read_text()).body
    contents = read_constant(body[0],"sources")
    binary = base64.b64decode(read_constant(body[1],"binary_asset"),validate=True)
    hashes = {k:hashlib.sha256(v.encode()).hexdigest() for k,v in contents.items()}
    same(hashes,{k:digest(path) for k,path in package.paths().items()},"launched vs local sources")
    assets_hash = hashlib.sha256(binary).hexdigest()
    assets = read(HERE/"sid_assets.json")
    same(assets_hash,digest(HERE/"sid_assets.npz"),"bundled vs local binary")
    same(assets_hash,assets["asset_sha256"],"asset report")
    source = ROOT/"research/semantic_ids_20261118"
    book = read(source/"quantizer.json")
    same(digest(source/"codebooks.npz"),assets["books_sha256"],"original codebooks")
    same(assets["source_parts"],book["parts"],"asset production shards")
    require(len(set(book["parts"]))==16 and book["training_vectors"]==65536,"Unexpected training corpus for codebooks")
    with np.load(HERE/"sid_assets.npz",allow_pickle=False) as z, np.load(source/"codebooks.npz",allow_pickle=False) as original:
        for k in ("first","second"):
            require(z[k].shape==(64,128) and z[k].dtype==np.float32 and np.isfinite(z[k]).all()
                    and np.array_equal(z[k],original[k]),f"Residual codebook differs: {k}")
        cdf = z["cdf"]
        require(cdf.shape==(129,4096) and cdf.dtype==np.uint32 and np.all(cdf[:,1:]>=cdf[:,:-1])
                and np.array_equal(cdf[:-1].sum(axis=0),cdf[-1]),"Invalid random-code distribution")
        same({str(i):int(n) for i,n in enumerate(cdf[:-1,-1]) if n},assets["sample_size_by_category"],"frequency distribution")
        same(int(cdf[-1,-1]),assets["sampled_nonzero_unique_item_ids"],"frequency sample size")
        require(int(z["hash_seed"])==assets["hash_seed"]==6661118 and assets["sample_seed"]==31671,"Unexpected sampling seed")
    return {"id":SLUG,"launched_script_sha256":script_hash,"dependencies":DEPENDENCIES,"source_hashes":hashes,
            "asset_sha256":assets_hash,"books_sha256":assets["books_sha256"],"books_training_vectors":book["training_vectors"],
            "source_train_until":assets["source_timestamp_max"],"random_code_frequency_sample":int(cdf[-1,-1])}


def verify_inputs(args,manifest):
    previous_root = args.control.parents[1]
    original, prior = read(args.main/"campaign.json"), read(previous_root/"pilot.json")
    trusted = read(ROOT/"solution/leader-pilots-20261118/report.json")
    require(original["state"]==prior["state"]==trusted["state"]=="completed" and trusted["verification"]["local_replay"]=="passed",
            "Missing completed original, control, or verified prior release")
    campaign,control = digest(args.main/"campaign.json"),digest(args.control/"run.json")
    same(campaign,PINNED_CAMPAIGN,"pinned original campaign")
    same(control,PINNED_CONTROL,"pinned previous control")
    same(prior["source_campaign_sha256"],campaign,"control's original campaign")
    same(trusted["verification"]["training"]["source_campaign_sha256"],campaign,"locally verified control's original campaign")
    same(trusted["reference_sha256"]["validation"],digest(args.main/"ensemble-validation.parquet"),"original validation")
    same(trusted["reference_sha256"]["test"],digest(args.main/"submission-ensemble.parquet"),"original test predictions")
    same(trusted["reference_sha256"]["template"],digest(args.template),"test template")
    got = {k:digest(args.control/k) for k in ("run.json","validation_predictions.parquet","submission.parquet")}
    same(got,trusted["inputs"]["control"]["files"],"local control release inputs")
    same(got,read(previous_root/"comparison/report.json")["inputs"]["control"]["files"],"previous downloaded control inputs")
    anchor = digest(args.main/"seed-666/pretrained.pt")
    same(anchor,trusted["verification"]["training"]["source_checkpoint_sha256"],"pre-randomized original")
    meta = args.metadata/"impressions" if (args.metadata/"impressions").is_dir() else args.metadata
    raw = pl.read_parquet(sorted(meta.glob("*.parquet")),columns=["feed_id","timestamp"])
    t = raw["timestamp"].to_numpy()
    require(raw["feed_id"].n_unique()==len(raw) and t.min()>manifest["source_train_until"],
            "Randomized validation coverage or source chronology differs")
    splits = {"fit":int(np.count_nonzero(t<=1790110848)),"tuning":int(np.count_nonzero((t>1790110848)&(t<=1790233728))),
              "late":int(np.count_nonzero(t>1790233728))}
    same(splits,SPLIT_COUNTS,"official randomized fit/tuning/late")
    return {"main_sha256":campaign,"previous_control_sha256":control,"control_files":got,"starting_sha256":anchor,
            "previous_release_sha256":digest(ROOT/"solution/leader-pilots-20261118/report.json"),"randomized_feeds":splits,
            "no_sid_parameter_count":read(args.control/"run.json")["parameters"],"previous_audit":prior["audit"]}


def verify_arm(args,arm,assets,reference):
    run=args.download/"runs"/arm
    info=read(run/"run.json")
    same(info["state"],"completed",f"{arm} state")
    same(info["config"],{"seed":666,"arm":arm,"epochs":8,"batch_size":64},f"{arm} configuration")
    same(info["counts"],COUNTS,f"{arm} production pass")
    same(info["asset_sha256"],assets["asset_sha256"],f"{arm} assets")
    same(info["starting_sha256"],reference["starting_sha256"],f"{arm} starting model")
    expected_params=reference["no_sid_parameter_count"]+(65+4097)*128
    same(info["parameters"],expected_params,f"{arm} model capacity")
    prod=info["production"]
    rng = {"production_initial":prod["initial_rng"],"production_final":prod["final_rng"],
           "randomized_final":info["randomized_final_cuda_rng"]}
    require(all(isinstance(v,str) and re.fullmatch("[0-9a-f]{64}",v) for v in rng.values())
            and rng["production_initial"]!=rng["production_final"],f"{arm} invalid CUDA RNG states")
    require(len(prod["absolute_bias"])==9 and np.isfinite(prod["absolute_bias"]).all()
            and len(prod["sid_norms"])==2 and np.isfinite(prod["sid_norms"]).all()
            and min(prod["sid_norms"])>=0 and np.isfinite(prod["loss"]),f"{arm} invalid production report")
    skips={"production":prod["scaler_skips"],"randomized":info["randomized_scaler_skips"]}
    steps={"production":COUNTS["steps"],"randomized":8*((SPLIT_COUNTS["fit"]+63)//64)}
    require(all(type(skips[k]) is int and 0<=skips[k]<v for k,v in steps.items()),f"{arm} invalid scaler counts")
    hist=info["history"]
    same([e["epoch"] for e in hist],list(range(9)),f"{arm} randomized epochs")
    for e in hist:
        require(np.isfinite(e["tuning"]["ndcg"]) and (e["epoch"]==0 or np.isfinite(e["loss"])),f"{arm} nonfinite training history")
    chosen=max(hist,key=lambda e:e["tuning"]["ndcg"])
    same(chosen["epoch"],info["selected_epoch"],f"{arm} earliest best tuning checkpoint")
    frame=checked_scores(run/"validation_predictions.parquet",labels=True)
    for split,flag in (("tuning",True),("holdout",False)):
        rows=frame.filter(pl.col("tuning")==flag)
        actual=ranking_metrics(rows["feed_id"],rows["target"],rows["score"])
        same(info[split],actual,f"{arm} raw-logit {split} metrics")
    same(chosen["tuning"]["ndcg"],info["tuning"]["ndcg"],f"{arm} selected checkpoint score")
    return {"parameters":expected_params,"rng":rng,"steps":steps,"skipped_scaler_steps":skips,
            "optimizer_updates":{k:v-skips[k] for k,v in steps.items()},"sid_norms":prod["sid_norms"],
            "selected_epoch":chosen["epoch"],"hashes":{k:digest(run/k) for k in
            ("warm.pt","model.pt","run.json","validation_predictions.parquet","submission.parquet")}}


def verify_download(args,assets,reference):
    d=args.download
    same(read(d/"source-hashes.json"),assets["source_hashes"],"downloaded training/evaluation sources")
    for name in ("protocol.json","sid_assets.json"):
        same(digest(d/name),assets["source_hashes"][name],name)
    same(digest(d/"sid_assets.npz"),assets["asset_sha256"],"downloaded binary")
    job=read(d/"sid-pilot.json")
    require(job["state"]==job["phase"]=="completed","Remote pilot did not finish")
    same(job["asset_sha256"],assets["asset_sha256"],"job codebook")
    for k in ("main_sha256","previous_control_sha256"):
        same(job[k],reference[k],f"job {k}")
    same(job["audit"],reference["previous_audit"],"prior and current production-key audit")
    require(job["audit"]["state"]=="passed" and job["audit"]["keys"]==["feed_id","item_id","pos"]
            and all(job["audit"][k]==COUNTS[k] for k in ("feeds","parts","candidates")),"Invalid production key audit")
    devices=job["devices"]
    require(isinstance(devices,list) and 1<=len(devices)<=2 and
            all(isinstance(name,str) and name.strip() and name!="cpu" for name in devices),"Missing CUDA device names")
    arms={k:verify_arm(args,k,assets,reference) for k in ("semantic","random")}
    same(arms["semantic"]["rng"],arms["random"]["rng"],"semantic vs random CUDA RNG endpoints")
    same(arms["semantic"]["steps"],arms["random"]["steps"],"paired batch counts")
    return {"devices_reported":devices,"same_device_model":len(set(devices))==1,"audit":job["audit"],
            "device_evidence":"Device names are reported by the job; individual arm GPU serial numbers were not recorded.",
            "dataset_shards":"Indices 4+8k, k=0..63, enforced by the verified staging and training sources",
            "arms":arms,"paired_rng_endpoints_equal":True,"scaler_skips_equal":{
                phase:arms["semantic"]["skipped_scaler_steps"][phase]==arms["random"]["skipped_scaler_steps"][phase]
                for phase in ("production","randomized")}}


def collect(args):
    assets=verify_package(args)
    reference=verify_inputs(args,assets)
    if args.preflight:
        print(json.dumps({"state":"local_inputs_verified","script_sha256":assets["launched_script_sha256"],
                          "source_files":len(assets["source_hashes"]),"randomized_feeds":reference["randomized_feeds"]}),flush=True)
        return
    verified=verify_download(args,assets,reference)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        stage=Path(tmp)/"release"
        assess.assess(SimpleNamespace(main=args.main,control=args.control,runs=args.download/"runs",
                      template=args.template,metadata=args.metadata,output=stage,verify_remote=args.download/"comparison"))
        report=read(stage/"report.json")
        proof={"state":"verified","collector_sha256":digest(Path(__file__)),"bundle":assets,"inputs":reference,
               "training":verified,"remote_report_sha256":digest(args.download/"comparison/report.json"),
               "local_report_sha256":digest(stage/"report.json"),"per_feed_sha256":digest(stage/"per_feed.parquet"),
               "selected_file":report["selected_file"],"released_sha256":report["test"]["selected_submission_sha256"]}
        (stage/"verification.json").write_text(json.dumps(proof,indent=2,allow_nan=False)+"\n")
        if not args.output.exists() or not any(args.output.iterdir()):
            os.replace(stage,args.output)
        else:
            assess.verify_replay(stage,args.output)
            proof["local_report_sha256"]=digest(args.output/"report.json")
            proof["per_feed_sha256"]=digest(args.output/"per_feed.parquet")
            proof["released_sha256"]=read(args.output/"report.json")["test"]["selected_submission_sha256"]
            if (args.output/"verification.json").is_file():
                same(read(args.output/"verification.json"),proof,"existing release provenance")
            else:
                (stage/"verification.json").write_text(json.dumps(proof,indent=2,allow_nan=False)+"\n")
                os.replace(stage/"verification.json",args.output/"verification.json")
    print(json.dumps({"state":"verified","selected":report["selected_file"],"decision":report["decision"],
                      "release":str(args.output),"scaler_skips_equal":verified["scaler_skips_equal"]}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k,v in {"download":TEMP/"sid-results/sid-pilot","bundle":TEMP/"sid-pilot/run.py",
                "main":TEMP/"results/train-r02","control":TEMP/"leader-results/leader-pilots/runs/control",
                "metadata":Path("/tmp/avito-model-plan/real_val/impressions"),
                "template":Path("/tmp/avito-ml-cup-2026/neural-raw/test/sample_submission.parquet"),
                "output":ROOT/"solution/sid-prefix-pilot-20261118"}.items():
        parser.add_argument("--"+k,type=Path,default=v)
    parser.add_argument("--preflight",action="store_true",help="Verify the launched package, assets and pinned historical inputs only")
    collect(parser.parse_args())
