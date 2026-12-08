"""Retain matched production updates after the original randomized adaptation."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from experiments.neural_fulltrain_20261117.compare import (
    KEYS, checked_scores, digest, independent_ensemble, ordinal, paired_bootstrap, per_feed_ndcg,
)
from experiments.target_039.checkpoint_bridge.measure import (
    ARCHIVE, FEATURES, RAW, model_of, sorted_scores,
)
from experiments.target_039.production_coverage.full_compare import load_reference
from neural_data import FeedData
from neural_prepare import write_json
from neural_train import FIT_END, predictions

HERE = Path(__file__).resolve().parent
SID = Path("solution/sid-next-item-20261118/per_feed.parquet")
COVERAGE = Path("/tmp/avito-production-coverage-kaggle-results-v1")
PRIOR = Path("/tmp/avito-coverage-delta-data/priors/item_priors.parquet")
WORK = Path("/tmp/avito-coverage-weight-transfer")
SEEDS = (666, 42)
ARMS = ("wide", "repeat")
SCALES = {"half":0.5, "full":1.0}
PRIOR_SHA256 = "8196fe48d75732ddf907925ce04c15af8fcd2716d2905d8923affb5e7816fee2"


def read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def checkpoints(seed):
    archive = ARCHIVE / f"seed-{seed}"
    history = json.loads((HERE.parent / "production_coverage/full-training.json").read_text())
    lineage = history["seeds"][str(seed)]
    paths = {"P":archive/"pretrained.pt","R":archive/"model.pt","resume":archive/"pretrain-last.pt"}
    for arm in ARMS:
        paths[arm] = COVERAGE / f"seed-{seed}" / arm / "production.pt"
    hashes = {name:digest(path) for name,path in paths.items()}
    if (hashes["resume"] != lineage["inputs"]["source_sha256"] or
            any(hashes[arm] != lineage["files"][f"{arm}/production.pt"] for arm in ARMS)):
        raise ValueError("Production weights differ from the verified continuation receipt")
    p, r, resume = (read_checkpoint(paths[name]) for name in ("P","R","resume"))
    for attr in ("model_params","feature_names","normalization"):
        if not p[attr] == r[attr] == resume[attr]:
            raise ValueError(f"Ancestors disagree on {attr}")
    if p["epoch"] != 0 or r["epoch"] <= 0 or resume["config"]["seed"] != seed:
        raise ValueError("Unexpected original checkpoint lineage")
    if any(not value.equal(resume["state_dict"][name]) for name,value in p["state_dict"].items()):
        raise ValueError("Original production and continuation ancestor differ")
    children = {arm:read_checkpoint(paths[arm]) for arm in ARMS}
    return p, r, children, hashes


def transfer(p, r, after, scale):
    state_p, state_r = p["state_dict"], r["state_dict"]
    if not state_p.keys() == state_r.keys() == after.keys():
        raise ValueError("Production and randomized model parameters are not aligned")
    result = {}
    for name, origin in state_p.items():
        continued, tuned = after[name], state_r[name]
        if (origin.shape != continued.shape or origin.shape != tuned.shape
                or origin.dtype != continued.dtype or origin.dtype != tuned.dtype):
            raise ValueError(f"Checkpoint tensors differ at {name}")
        if origin.is_floating_point():
            value = (tuned.double() + scale * (continued.double() - origin.double())).to(tuned.dtype)
            if not value.isfinite().all():
                raise ValueError(f"Nonfinite transferred parameter at {name}")
            result[name] = value
        else:
            if not origin.equal(continued) or not origin.equal(tuned):
                raise ValueError(f"Transfer would change a nonfloating tensor at {name}")
            result[name] = tuned
    return {**r, "state_dict":result}


def frame_for(seed_dir, name, fingerprint):
    receipt = seed_dir / f"{name}.json"
    parquet = seed_dir / f"{name}.parquet"
    if not receipt.is_file():
        return None
    row = json.loads(receipt.read_text())
    if row["inputs"] != fingerprint or row["forecast_sha256"] != digest(parquet):
        raise ValueError(f"Saved forecast differs from the fixed inputs at {parquet}")
    return parquet


def fingerprint(hashes):
    return {"checkpoints":hashes, "priors_sha256":digest(PRIOR),
            "protocol_sha256":digest(HERE/"protocol.json"), "runner_sha256":digest(__file__)}


def infer(seed, work, batch):
    p, r, after, hashes = checkpoints(seed)
    recorded = fingerprint(hashes)
    if recorded["priors_sha256"] != PRIOR_SHA256:
        raise ValueError("Use the exact canonical priors")
    names = {"control":r}
    names.update({f"{arm}_{dose}":transfer(p,r,after[arm],scale)
                  for dose,scale in SCALES.items() for arm in ARMS})
    for arm in ARMS:
        zero = transfer(p,r,after[arm],0.)
        if any(not value.equal(r["state_dict"][name]) for name,value in zero["state_dict"].items()):
            raise ValueError("Zero-dose checkpoint must equal the original randomized checkpoint")
    path = work / f"seed-{seed}"
    path.mkdir(parents=True,exist_ok=True)
    pending = [name for name in names if frame_for(path,name,recorded) is None]
    if not pending:
        return
    expected, *_ = load_reference(RAW,ARCHIVE,SID)
    data = FeedData(RAW,features=FEATURES,prior_table=PRIOR,feature_names=r["feature_names"],
                    history_limit=r["model_params"]["history_limit"])
    data.set_normalization(r["normalization"])
    hold = np.flatnonzero(data.feeds["timestamp"].to_numpy()>FIT_END)
    widths, history = np.diff(data.offsets)[hold], np.diff(data.history_offsets)[hold]
    hold = hold[np.lexsort((widths,history//16))]
    options = SimpleNamespace(batch_size=batch,device="cpu")
    for name in pending:
        score = sorted_scores(predictions(model_of(names[name]),data,hold,options),expected)
        out = path / f"{name}.parquet"
        partial = out.with_suffix(".parquet.partial")
        expected.select(*KEYS,"target","tuning").with_columns(pl.Series("score",score)).write_parquet(partial)
        partial.replace(out)
        receipt = {"inputs":recorded,"forecast_sha256":digest(out),"rows":len(score)}
        write_json(path/f"{name}.json",receipt)
        print(json.dumps({"seed":seed,"arm":name,"rows":len(score),"sha256":receipt["forecast_sha256"]}),flush=True)


def collect(work):
    baseline, meta, base_rank, base_ndcg, incumbent, provenance = load_reference(RAW,ARCHIVE,SID)
    feed,item,target = (baseline[key].to_numpy() for key in (*KEYS,"target"))
    gate = meta["sid_active"].to_numpy()
    names = ["control", *[f"{arm}_{dose}" for dose in SCALES for arm in ARMS]]
    fixed = checked_scores(ARCHIVE/"seed-2026/validation_predictions.parquet",baseline,labels=True)
    fixed_rank = ordinal(feed,item,fixed["score"].to_numpy())
    verified, parity = {}, {}
    forecasts = {name:[] for name in names}
    archived = []
    for seed in SEEDS:
        _, _, _, source = checkpoints(seed)
        path = work/f"seed-{seed}"
        receipt = fingerprint(source)
        verified[seed] = {}
        scores = checked_scores(ARCHIVE/f"seed-{seed}/validation_predictions.parquet",baseline,labels=True)
        archived.append(scores)
        for name in names:
            case = frame_for(path,name,receipt)
            if case is None:
                raise ValueError(f"Missing completed forecast {seed}/{name}")
            forecasts[name].append(checked_scores(case,baseline,labels=True))
            verified[seed][name] = digest(case)
        local, original = forecasts["control"][-1]["score"].to_numpy(), scores["score"].to_numpy()
        difference = np.abs(local-original)
        parity[seed] = {
            "mean_absolute_logit":float(difference.mean()),"largest_absolute_logit":float(difference.max()),
            "rank_changes":int((ordinal(feed,item,local)!=ordinal(feed,item,original)).sum()),
        }
        if parity[seed]["largest_absolute_logit"] > .002:
            raise ValueError("CPU baseline differs too much from archived r02 inference")

    np.testing.assert_array_equal(independent_ensemble([*archived,fixed]),base_rank)
    values = {"r02":base_ndcg,"sid":incumbent}
    for name, pair in forecasts.items():
        wide_rank = independent_ensemble(pair)
        replaced = independent_ensemble([*pair,fixed])
        blended = ordinal(feed,item,3*base_rank+wide_rank)
        values[f"direct_{name}"] = per_feed_ndcg(feed,target,wide_rank)[1]
        values[f"replace_{name}"] = np.where(gate,incumbent,per_feed_ndcg(feed,target,replaced)[1])
        values[f"blend25_{name}"] = np.where(gate,incumbent,per_feed_ndcg(feed,target,blended)[1])
        for seed, scores in zip(SEEDS,pair,strict=True):
            values[f"single_{seed}_{name}"] = per_feed_ndcg(feed,target,ordinal(feed,item,scores["score"].to_numpy()))[1]
    contrasts = [("replace_control","sid"),("blend25_control","sid")]
    for dose in SCALES:
        for variant in ("direct","replace","blend25",*[f"single_{seed}" for seed in SEEDS]):
            w,t = (f"{variant}_{arm}_{dose}" for arm in ARMS)
            contrasts.extend(((w,t),(w,f"{variant}_control")))
            if variant in ("replace","blend25"):
                contrasts.append((w,"sid"))
    early = meta["tuning"].to_numpy()
    groups = meta["user_cluster"].to_numpy()
    waves = {}
    for name, take in (("early",early),("late",~early)):
        waves[name] = {
            "feeds":int(take.sum()),"ndcg":{key:float(value[take].mean()) for key,value in values.items()},
            "paired":{f"{a}_vs_{b}":paired_bootstrap((values[a]-values[b])[take],groups[take]) for a,b in contrasts},
        }
    return {"protocol_sha256":digest(HERE/"protocol.json"),"provenance":provenance,
            "canonical_priors_sha256":digest(PRIOR),"validated_forecast_sha256":verified,
            "baseline_cpu_parity":parity,"validation":waves}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed",type=int,choices=SEEDS)
    mode.add_argument("--output",type=Path)
    cli.add_argument("--work",type=Path,default=WORK)
    cli.add_argument("--threads",type=int,default=6)
    cli.add_argument("--batch",type=int,default=32)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.seed is not None:
        infer(args.seed,args.work,args.batch)
    else:
        write_json(args.output,collect(args.work))
