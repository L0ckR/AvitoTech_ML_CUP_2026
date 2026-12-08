"""Merge two fine-tuning seeds within each held buyer fold and compare their candidate rankings."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from avito_ranker.data.loader import plan_batches
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

from neural_prepare import write_json
from .. import validation
from ..swing.measure import ndcg, offsets
from ..warm_adaptation.run import within_feed
from . import finetune, folds, pool


def permutation(left, right):
    # Only the new hidden adapter units have independent initializations.
    def rows(layer):
        incoming = torch.cat([layer[0].weight,layer[0].bias[:,None]],dim=1)
        return F.normalize(incoming.double()), F.normalize(layer[2].weight.T.double())
    x, v = rows(left)
    y, w = rows(right)
    lhs, rhs = linear_sum_assignment((x @ y.T + v @ w.T).detach().cpu().numpy(),maximize=True)
    if not np.array_equal(lhs,np.arange(len(rhs))):
        raise ValueError("Incomplete hidden-unit assignment")
    return torch.from_numpy(rhs).to(right[0].weight.device)


@torch.no_grad()
def merge(checkpoint, a, b, args):
    original = [finetune.restore_model(checkpoint,m,args).eval() for m in (a,b)]
    left, right = [m.finetune_mlp for m in original]
    avg = {k:torch.lerp(x,b[k],.5) for k,x in a.items()}
    for name,_ in original[0].named_buffers():
        if not torch.equal(a[name],b[name]):
            raise ValueError("Source normalization changed across fine-tuning seeds")
    plain = finetune.restore_model(checkpoint,avg,args).eval()
    aligned = finetune.restore_model(checkpoint,avg,args).eval()
    ids = permutation(left,right)
    branch = aligned.finetune_mlp
    branch[0].weight.copy_((left[0].weight+right[0].weight[ids])*.5)
    branch[0].bias.copy_((left[0].bias+right[0].bias[ids])*.5)
    branch[2].weight.copy_((left[2].weight+right[2].weight[:,ids])*.5)
    wide = finetune.restore_model(checkpoint,avg,args).eval()
    m,h = left[0].in_features,left[0].out_features
    device = left[0].weight.device
    wide.finetune_mlp = nn.Sequential(nn.Linear(m,2*h),nn.GELU(),nn.Linear(2*h,left[2].out_features)).to(device)
    wide.finetune_mlp[0].weight.copy_(torch.cat([left[0].weight,right[0].weight]))
    wide.finetune_mlp[0].bias.copy_(torch.cat([left[0].bias,right[0].bias]))
    wide.finetune_mlp[2].weight.copy_(.5*torch.cat([left[2].weight,right[2].weight],dim=1))
    wide.finetune_mlp[2].bias.copy_(.5*(left[2].bias+right[2].bias))
    trial = torch.randn(128,m,generator=torch.Generator().manual_seed(741)).to(device)
    exact = .5*(left(trial)+right(trial))
    actual = wide.finetune_mlp(trial)
    torch.testing.assert_close(actual,exact,rtol=1e-5,atol=1e-6)
    return dict(first=original[0],second=original[1],plain=plain,aligned=aligned,branch_mean=wide), float((actual-exact).abs().max())


@torch.inference_mode()
def run(args):
    checkpoint, sha = finetune.source(args)
    src = finetune.EvaluationSplit("val",args)
    members = [args.source/(f"folds-{args.step}-expanded"+finetune.seed_suffix(seed)) for seed in args.seeds]
    reports = [json.loads((folder/"report.json").read_text()) for folder in members]
    for folder,r in zip(members,reports,strict=True):
        if r["proof"]["source_sha"] != sha or r["proof"]["expanded_sha"] != src.expanded_sha or pool.digest(folder/"oof.parquet")!=r["oof_sha"]:
            raise ValueError("Fold training source or observed rows changed")
    values, audit = {}, []
    folds_by_user = folds.upstream.user_folds(src.user_ids,5)
    for k,(_,held) in enumerate(folds_by_user):
        states = []
        for folder, report in zip(members,reports,strict=True):
            path = folder/f"fold-{k}.pt"
            note = report["folds"][k]
            if note["held_sha"]!=folds.fingerprint(src.slates.feed[held]) or note["weight_sha"]!=pool.digest(path):
                raise ValueError("A seed trained on a different held fold")
            states.append(torch.load(path,map_location="cpu",weights_only=True))
        a,b = states
        if any(a["fold"][key]!=b["fold"][key] for key in ("held_sha","train_sha","scale_sha")) or any(
                a[key]!=b[key] for key in ("mean","std")):
            raise ValueError("Cannot merge weights from different folds or feature scalers")
        src.apply_scaler(np.asarray(a["mean"],"f4"),np.asarray(a["std"],"f4"))
        models, err = merge(checkpoint,a["model"],b["model"],args)
        if not values:
            values = {arm:np.full(len(src.slates.iid),np.nan,"f4") for arm in models}
        for ids in plan_batches(src.feed_sizes,src.time_order(held),max_candidates=3600,max_feeds=32):
            batch = src.gather(ids)
            dense = models["first"].dense_features(batch)
            rows = batch.candidate_row[batch.candidate_mask].cpu().numpy()
            if np.isfinite(values["first"][rows]).any():
                raise ValueError("Repeated held-out prediction")
            with torch.autocast(args.device,dtype=torch.bfloat16):
                for arm,model in models.items():
                    values[arm][rows] = model(batch,dense)[batch.candidate_mask].float().cpu().numpy()
        audit.append(dict(fold=k,held=len(held),branch_function_max_error=err,weight_sha=[r["folds"][k]["weight_sha"] for r in reports]))
        print("fold",k,len(held),err,flush=True)
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("Incomplete held-out forecasts")
    frame = src.keys().with_columns(*[pl.Series(k,v) for k,v in values.items()]).sort(pool.KEYS)
    frame = frame.join(validation.read_labels(args.raw),on=pool.KEYS,how="left",validate="1:1",maintain_order="left")
    users = pl.DataFrame(dict(feed_id=src.slates.feed,user_id=src.user_ids))
    frame = frame.join(users,on="feed_id",how="left",validate="m:1",maintain_order="left")
    graph = args.source/"mean-544-val.parquet"
    saved = json.loads(graph.with_suffix(".json").read_text())
    if saved["prediction_sha256"]!=pool.digest(graph) or saved["model_sha256"]!=pool.digest(args.source/"mean-544.pt"):
        raise ValueError("Unexpected graph in the paired ensemble")
    frame = pool.join_exact(frame,graph,"score","graph")
    if len(frame)!=validation.EXPECTED["all"][1] or frame.null_count().to_numpy().any():
        raise ValueError("Official validation keys or labels are missing")
    f,t,y,u = [frame[k].to_numpy() for k in ("feed_id","timestamp","target","user_id")]
    start,n = offsets(f)
    off = np.r_[start,len(f)]
    scores = {k:within_feed(frame[k].to_numpy(),off) for k in values}
    scores["output_mean"] = .5*(scores["first"]+scores["second"])
    guide = within_feed(frame["graph"].to_numpy(),off)
    methods = ("output_mean","plain","aligned","branch_mean")
    for k in methods:
        scores["ensemble_"+k] = .5*(guide+within_feed(scores[k],off))
    pred = args.run/"val.parquet"
    folds.save_frame(frame.select(pool.KEYS).with_columns(*[pl.Series(k,v) for k,v in scores.items()]),pred)
    metrics = {k:ndcg(f,y,v) for k,v in scores.items()}
    waves = {}
    for name,use in (("all",np.ones(len(n),bool)),("early",(t[start]>validation.FIT_END)&(t[start]<=validation.TUNE_END)),
                     ("late",t[start]>validation.TUNE_END)):
        waves[name] = dict(feeds=int(use.sum()),ndcg={k:float(v[use].mean()) for k,v in metrics.items()},
            paired={k:pool.pair(metrics[k][use],metrics["ensemble_output_mean" if k.startswith("ensemble_") else "output_mean"][use],
                                u[start][use],f[start][use]) for k in metrics if k not in ("output_mean","ensemble_output_mean")})
    result = dict(seed_order=args.seeds,folds=audit,paired_device=args.device,prediction_sha=pool.digest(pred),waves=waves)
    write_json(args.run/"report.json",result)
    write_json(Path(__file__).with_name(f"adapter-merge-{args.step}-"+("-".join(map(str,args.seeds)))+".json"),result)
    print({k:v["ndcg"] for k,v in waves.items()},flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=Path(".cache/target040/graph192-601"))
    p.add_argument("--seeds",nargs=2,type=int,default=[3407,4481])
    p.add_argument("--step",type=int,default=512)
    p.add_argument("--raw",type=Path,default=Path(".cache/target040/raw/competition"))
    p.add_argument("--r02-dir",type=Path,default=Path(".cache/target040/graph-pool"))
    p.add_argument("--items",type=Path,default=Path(".cache/target040/item-response/items.parquet"))
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.set_defaults(expanded=True)
    args = p.parse_args()
    if args.seeds[0]==args.seeds[1]:
        p.error("Two independently trained seeds are required")
    args.run = args.source/(f"adapter-merge-{args.step}-"+"-".join(map(str,args.seeds)))
    args.run.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    run(args)
