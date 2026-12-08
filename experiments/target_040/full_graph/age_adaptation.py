"""Fine-tune on a mix of normal and delayed donor graphs and score both regimes on future buyers."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from avito_ranker.training import finetune as upstream

from neural_prepare import write_json
from .. import validation
from ..donors import DonorIndex, NAMES
from ..swing.measure import ndcg, offsets
from . import finetune, graph_age, pool, train


def run(args):
    source, source_sha = finetune.source(args)
    match_path = Path(".cache/target040/graph-age/match.json")
    age = json.loads(match_path.read_text())
    donors = DonorIndex()
    if donors.signature != age["graph_sha"] or not age["improves_all"]:
        raise ValueError("Graph cutoff must improve coverage matching on all three measures")
    cutoff = age["cutoffs"][str(age["selected_lag"])]
    control_dir = args.source / f"finetune-{args.step}"
    receipt = json.loads((control_dir/"validation.json").read_text())
    control_path = control_dir/"adapted.pt"
    if pool.digest(control_path) != receipt["adapted_sha"]:
        raise ValueError("Temporal fine-tuning control has changed")
    saved = torch.load(control_path,map_location="cpu",weights_only=True)
    data = finetune.EvaluationSplit("val",args)
    fit, hold = finetune.indices(data,args)
    mean, std = data.scaler(fit)
    data.apply_scaler(mean,std)
    recipe = upstream.load_finetune_recipe()
    proof = receipt["training"]
    cohort_sha = hashlib.sha256(np.sort(data.slates.feed[fit]).astype("<i4").tobytes()).hexdigest()
    checks = dict(source_sha=source_sha, fit_feed_sha=cohort_sha, seed=args.seed, inputs=data.extra_names,
                  scale_sha=hashlib.sha256(mean.tobytes()+std.tobytes()).hexdigest(), recipe=vars(recipe),
                  items_sha=pool.digest(args.items), source_r02_sha=pool.digest(data.r02_path),
                  upstream_sha=pool.digest(Path(upstream.__file__)), device=args.device)
    if saved["proof"] != proof or any(v != proof[k] for k,v in checks.items()) or data.graph.shape[1] != len(NAMES):
        raise ValueError("Comparison must reuse the control's optimizer, source, split and scaling")
    normal = data.graph
    delayed = torch.as_tensor(np.concatenate([donors.for_shard(graph_age.before(s,cutoff))
                              for s,_ in data.feeds_by_part.values()]),device=args.device)
    selected = np.random.default_rng(17951).choice(fit, len(fit)//2, replace=False)
    mask = np.isin(np.arange(len(data.feed_sizes)),selected)
    if mask[hold].any():
        raise ValueError("A held buyer entered the augmented training roster")
    row_mask = torch.as_tensor(np.repeat(mask,data.feed_sizes),device=args.device)
    identity = dict(control_sha=receipt["adapted_sha"], match_sha=pool.digest(match_path),
                    train_feeds=len(fit), augmented_feeds=len(selected), augmented_candidates=int(row_mask.sum().item()),
                    selected_sha=hashlib.sha256(np.sort(data.slates.feed[selected]).astype("<i4").tobytes()).hexdigest())
    path = args.run/"adapted.pt"
    if not path.exists():
        data.graph = torch.where(row_mask[:, None], delayed, normal)
        augmented = upstream.train_fold_model(source,data,fit,args.seed,recipe)
        train.atomic_save(path, dict(identity=identity, model=augmented.state_dict()))
        del augmented
    weights = torch.load(path,map_location="cpu",weights_only=True)
    if weights["identity"] != identity:
        raise ValueError("Augmentation checkpoint belongs to a different training pair")
    models = {"control":finetune.restore_model(source,saved["model"],args),
              "augmented":finetune.restore_model(source,weights["model"],args)}
    scores = None
    for state, graph in (("native",normal), ("delayed",delayed)):
        data.graph = graph
        for model, ranker in models.items():
            result = data.predict(ranker,hold).rename({"score":state+"_"+model})
            scores = result if scores is None else scores.join(result,on=pool.KEYS,how="left",validate="1:1",maintain_order="left")
    reference = pl.read_parquet(control_dir/"held.parquet",columns=[*pool.KEYS,"adapted"]).rename({"adapted":"stored"})
    if pool.digest(control_dir/"held.parquet") != receipt["held_sha"]:
        raise ValueError("Stored temporal control forecast differs from validation")
    feeds = pl.DataFrame({"feed_id":data.slates.feed,"user_id":data.user_ids})
    scores = (scores.join(reference,on=pool.KEYS,how="left",validate="1:1")
              .join(validation.read_labels(args.raw),on=pool.KEYS,how="left",validate="1:1")
              .join(feeds,on="feed_id",how="left",validate="m:1").sort(pool.KEYS))
    if len(scores) != 662210 or scores.null_count().to_numpy().any():
        raise ValueError("Missing held candidates")
    f,y,t,u = [scores[k].to_numpy() for k in ("feed_id","target","timestamp","user_id")]
    start,_ = offsets(f)
    columns = ("native_control","native_augmented","delayed_control","delayed_augmented","stored")
    values = {name:ndcg(f,y,scores[name].to_numpy()) for name in columns}
    waves = {}
    for name,select in (("early",t[start]<=validation.TUNE_END),("late",t[start]>validation.TUNE_END)):
        if select.sum() != validation.EXPECTED[name][0]:
            raise ValueError("Incomplete temporal holdout")
        waves[name] = dict(feeds=int(select.sum()),ndcg={k:float(v[select].mean()) for k,v in values.items()},
                           paired={g:pool.pair(values[g+"_augmented"][select],values[g+"_control"][select],
                                             u[start][select],f[start][select]) for g in ("native","delayed")})
    dest = args.run/"held.parquet"
    scores.select(*pool.KEYS,*columns).write_parquet(dest)
    report = dict(recipe=identity, step=args.step, lag_days=age["selected_lag"], model_sha=pool.digest(path),
                  forecast_sha=pool.digest(dest), waves=waves)
    write_json(Path(__file__).with_name(f"age-adaptation-{args.step}.json"),report)
    print(waves,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=Path(".cache/target040/graph192-601"))
    p.add_argument("--step",type=int,default=512)
    p.add_argument("--raw",type=Path,default=Path(".cache/target040/raw/competition"))
    p.add_argument("--r02-dir",type=Path,default=Path(".cache/target040/graph-pool"))
    p.add_argument("--items",type=Path,default=Path(".cache/target040/item-response/items.parquet"))
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--cuda-memory-gib",type=float,default=3.5)
    p.set_defaults(seed=3407,expanded=False)
    args = p.parse_args()
    args.run = args.source/f"age-adaptation-{args.step}"
    args.run.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    if args.device=="cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.,args.cuda_memory_gib*2**30/torch.cuda.get_device_properties(0).total_memory))
    with (args.run/"train.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
