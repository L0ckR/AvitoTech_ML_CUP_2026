"""Test a fixed midpoint of original-r02 production and randomized weights."""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from experiments.neural_fulltrain_20261117.compare import KEYS, checked_scores, digest, ordinal, paired_bootstrap, per_feed_ndcg
from neural_data import FeedData
from neural_model import HistoryRanker
from neural_train import FIT_END, TUNE_END, predictions

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARCHIVE = Path("/tmp/avito-fulltrain/results/train-r02")
PROD_CACHE = Path("/tmp/avito-observation-neural-039")
RAW = Path("/tmp/avito-model-plan/real_val")
FEATURES = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features/val")
PREPARATION = Path("/tmp/avito-fulltrain/results/prepare-r01/prepared/preparation.json")


def checkpoint_pair():
    paths = {name: ARCHIVE/"seed-666"/file for name,file in (("p","pretrained.pt"),("r","model.pt"))}
    bundles = {name:torch.load(path,map_location="cpu",weights_only=True) for name,path in paths.items()}
    p,r = bundles["p"],bundles["r"]
    if p["epoch"] != 0 or r["epoch"] < 1:
        raise ValueError("Expected trained randomized R and its original P ancestor")
    for field in ("model_params","feature_names","normalization"):
        if p[field] != r[field]:
            raise ValueError(f"Endpoint checkpoint contract differs: {field}")
    if p["state_dict"].keys() != r["state_dict"].keys():
        raise ValueError("Endpoint state dict fields differ")
    mid = {}
    changed=0
    for name, u in p["state_dict"].items():
        v = r["state_dict"][name]
        if u.shape!=v.shape or u.dtype!=v.dtype:
            raise ValueError(f"Incompatible state tensor: {name}")
        if u.is_floating_point():
            if not (u.isfinite().all() and v.isfinite().all()):
                raise ValueError(f"Nonfinite endpoint weights: {name}")
            mid[name]=((u.double()+v.double())*.5).to(u.dtype)
            changed+=int((u!=v).sum())
        elif torch.equal(u,v):
            mid[name]=u.clone()
        else:
            raise ValueError(f"Nonfloating buffers differ at {name}")
    if not changed:
        raise ValueError("Checkpoint interpolation has identical endpoints")
    return p,r,{**p,"state_dict":mid},paths,changed


def model_of(state):
    model=HistoryRanker(**state["model_params"])
    model.load_state_dict(state["state_dict"],strict=True)
    return model.eval()


def official_inputs():
    scan = pl.scan_parquet(sorted((RAW/"impressions").glob("*.parquet"))).filter(pl.col("timestamp")>FIT_END)
    metadata=scan.select("feed_id","timestamp","user_id").with_columns(pl.col("feed_id").cast(pl.Int64)).sort("feed_id").collect()
    expected = scan.select("feed_id","item_id","target",(pl.col("timestamp")<=TUNE_END).alias("tuning")).explode(
        "item_id","target"
    ).with_columns(pl.col(KEYS).cast(pl.Int64),pl.col("target").cast(pl.Int8)).sort(KEYS).collect()
    if (metadata.height,len(expected))!=(6880,662210) or expected.select(pl.struct(KEYS).n_unique()).item()!=len(expected):
        raise ValueError("Wrong raw feed or candidate coverage")
    return metadata,expected


def sorted_scores(frame,expected):
    result=frame.with_columns(pl.col(KEYS).cast(pl.Int64)).sort(KEYS)
    if not result.select(*KEYS,"target").equals(expected.select(*KEYS,"target")) or not result["score"].is_finite().all():
        raise ValueError("Real CPU predictions differ from raw keys/labels")
    return result["score"].to_numpy()


def eval_predictions(p,r,mid,paths,expected,prior,batch):
    data=FeedData(RAW,features=FEATURES,prior_table=prior,feature_names=p["feature_names"],
                  history_limit=p["model_params"]["history_limit"])
    data.set_normalization(p["normalization"])
    held=np.flatnonzero(data.feeds["timestamp"].to_numpy()>FIT_END)
    chunk_sizes=np.diff(data.offsets)
    history=np.diff(data.history_offsets)
    held=held[np.lexsort((chunk_sizes[held],history[held]//16))]
    options=SimpleNamespace(batch_size=batch,device="cpu")

    cached_meta=json.loads((PROD_CACHE/"manifest.json").read_text())
    cache=(pl.scan_parquet(PROD_CACHE/"validation.parquet").filter(pl.col("timestamp")>FIT_END)
          .select(*KEYS,"target",pl.col("raw").alias("score")).collect())
    if cached_meta["anchor_sha256"]!=digest(paths["p"]):
        raise ValueError("Production logit cache is from another checkpoint")
    p_score=sorted_scores(cache,expected)
    indices=held[np.linspace(0,len(held)-1,64,dtype=int)]
    probed=predictions(model_of(p),data,indices,options).with_columns(pl.col(KEYS).cast(pl.Int64)).sort(KEYS)
    old=cache.with_columns(pl.col(KEYS).cast(pl.Int64)).join(probed.select(KEYS),on=KEYS,how="semi").sort(KEYS)
    if not old.select(*KEYS,"target").equals(probed.select(*KEYS,"target")):
        raise ValueError("Production cache changed label or key on CPU replay")
    diff=float(np.max(np.abs(old["score"].to_numpy()-probed["score"].to_numpy())))
    if diff>2e-5:
        raise ValueError(f"Production P cache fails FP32 numerical replay ({diff:g})")
    print(json.dumps({"p_cpu_cache_replay_feeds":len(indices),"p_max_logit_delta":diff}),flush=True)
    raw = {"p":p_score}
    for name,state in (("r",r),("weight_midpoint",mid)):
        t=time.monotonic()
        raw[name]=sorted_scores(predictions(model_of(state),data,held,options),expected)
        print(json.dumps({"inference":name,"rows":len(raw[name]),"elapsed_s":time.monotonic()-t}),flush=True)
    raw["logit_midpoint"]=((raw["p"].astype(np.float64)+raw["r"].astype(np.float64))*.5).astype(np.float32)
    return raw,diff


def assess(raw,meta,expected):
    feed,item,y = (expected[k].to_numpy() for k in (*KEYS,"target"))
    archive_r=checked_scores(ARCHIVE/"seed-666/validation_predictions.parquet",expected=expected,labels=True)["score"].to_numpy()
    fixed = [
        ordinal(feed,item,checked_scores(ARCHIVE/f"seed-{seed}/validation_predictions.parquet",expected=expected,labels=True)["score"].to_numpy())
        for seed in (42,2026)
    ]
    released = checked_scores(ARCHIVE/"ensemble-validation.parquet",expected=expected,labels=True)["score"].to_numpy()
    np.testing.assert_array_equal(released,ordinal(feed,item,sum(fixed)+ordinal(feed,item,archive_r)))
    raw["archived_r"]=archive_r
    solo={k:ordinal(feed,item,s) for k,s in raw.items()}
    mixture={k:ordinal(feed,item,sum(fixed)+rank) for k,rank in solo.items()}
    solo_metrics,ens_metrics = (
        {name:per_feed_ndcg(feed,y,points)[1] for name,points in table.items()}
        for table in (solo,mixture)
    )
    ids,starts=np.unique(feed,return_index=True)
    np.testing.assert_array_equal(ids,meta["feed_id"])
    users=meta["user_id"].to_numpy()
    units=np.where(users>0,users,-ids-1)
    wave=meta["timestamp"].to_numpy()<=TUNE_END
    comparisons={}
    for label,mask in (("early",wave),("late",~wave)):
        statements={}
        for kind,metric in (("single",solo_metrics),("ensemble_other_r02_seeds",ens_metrics)):
            pairs = {
                "weights_vs_p":("weight_midpoint","p"),"weights_vs_r":("weight_midpoint","r"),
                "weights_vs_logits":("weight_midpoint","logit_midpoint"),
                "logits_vs_p":("logit_midpoint","p"),"logits_vs_r":("logit_midpoint","r"),
                "local_r_vs_archived_r":("r","archived_r"),
                "weights_vs_archived_r":("weight_midpoint","archived_r"),
            }
            statements[kind]={
                "ndcg":{k:float(m[mask].mean()) for k,m in metric.items()},
                "paired":{k:paired_bootstrap((metric[a]-metric[b])[mask],units[mask]) for k,(a,b) in pairs.items()},
            }
        comparisons[label]=statements
    err=np.abs(raw["r"]-archive_r)
    align_r={"max_absolute_logit_delta":float(err.max()),"mean_absolute_logit_delta":float(err.mean()),
             "rank_changes":int((solo["r"]!=solo["archived_r"]).sum())}
    return comparisons,align_r


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, default=Path("/tmp/avito-checkpoint-bridge-039"))
    parser.add_argument("--prior", type=Path, default=ROOT/"solution/item_priors.parquet")
    parser.add_argument("--threads",type=int,default=7)
    parser.add_argument("--batch",type=int,default=24)
    parser.add_argument("--output",type=Path,default=HERE/"results.json")
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    started=time.monotonic()
    p,r,mid,paths,changes=checkpoint_pair()
    meta,expected=official_inputs()
    raw,diff=eval_predictions(p,r,mid,paths,expected,args.prior,args.batch)
    comparisons,parity=assess(raw,meta,expected)
    args.scratch.mkdir(parents=True,exist_ok=True)
    logits=args.scratch/"raw-validation.parquet"
    expected.with_columns(*(pl.Series(k,v) for k,v in raw.items())).write_parquet(logits,compression="zstd")
    released_priors=json.loads(PREPARATION.read_text())["prior_map"]["tables"][0]["sha256"]
    report={"state":"completed","protocol_sha256":digest(HERE/"protocol.json"),
            "parents":{k:{"sha256":digest(path),"epoch":s["epoch"]} for (k,path),s in zip(paths.items(),(p,r))},
            "matching_shape_feature_names_and_normalization":True,"changed_floating_parameter_values":changes,
            "p_logit_cache_cpu_parity_max_abs":diff,"archived_r_logit_parity":parity,
            "local_prior_table_sha256":digest(args.prior),"archived_prior_table_sha256":released_priors,
            "input_prior_bytes_match_archive":digest(args.prior)==released_priors,
            "raw_validation":{"file":str(logits),"sha256":digest(logits),"feeds":meta.height,"candidate_rows":len(expected)},
            "evaluation":comparisons,"elapsed_s":time.monotonic()-started}
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report["evaluation"]),flush=True)


if __name__=="__main__":
    main()
