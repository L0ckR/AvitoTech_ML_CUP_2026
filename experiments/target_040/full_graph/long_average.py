"""Average nonoverlapping SWA windows from one training trajectory and compare with averaging predictions."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import torch

from neural_prepare import write_json
from ..aligned_history.compare import compare_files
from . import pool, train


def build(args):
    cfg = json.loads((args.source/"config.json").read_text())
    weights = {}
    hashes = {}
    recipe = None
    buffers = set(dict(train.make_model(cfg["width"],cfg["seed"],"cpu").named_buffers()))
    for n in args.steps:
        path = args.source/f"mean-{n}.pt"
        record = torch.load(path,map_location="cpu",weights_only=True)
        native = json.loads((args.source/f"mean-{n}-val.json").read_text())
        hashes[str(n)] = pool.digest(path)
        if (record["step"] != n or record["window"] != train.AVERAGE_LENGTH or native["model_sha256"] != hashes[str(n)]
                or (recipe is not None and record["recipe_id"] != recipe)):
            raise ValueError("SWA inputs must have the same trajectory, duration and validation lineage")
        recipe = record["recipe_id"]
        state = record["model"]
        if not weights:
            weights = {k:x.double() for k,x in state.items()}
        else:
            if state.keys()!=weights.keys():
                raise ValueError("Incompatible checkpoint architectures")
            for k,x in state.items():
                if k in buffers:
                    if not torch.equal(weights[k],x.double()):
                        raise ValueError("Source normalization changed inside the averaging interval")
                else:
                    weights[k].add_(x)
    model = {k:(v if k in buffers else v/len(args.steps)).to(state[k].dtype) for k,v in weights.items()}
    signature = dict(parent_recipe=recipe,source_sha=hashes,steps=args.steps,window_each=train.AVERAGE_LENGTH,
                     source_config_sha=pool.digest(args.source/"config.json"))
    identity = hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    model_path = args.run/f"mean-{args.steps[-1]}.pt"
    if model_path.exists():
        prior = torch.load(model_path,map_location="cpu",weights_only=True)
        if prior["recipe_id"]!=identity or any(not torch.equal(v,prior["model"][k]) for k,v in model.items()):
            raise ValueError("Existing average uses different weights")
    else:
        train.atomic_save(model_path,dict(model=model,recipe_id=identity,window=len(args.steps)*train.AVERAGE_LENGTH,
                                         step=args.steps[-1]))
    write_json(args.run/"config.json",dict(**cfg,averaging=signature))
    write_json(args.run/"average.json",dict(**signature,model_sha=pool.digest(model_path)))
    print(model_path,identity,flush=True)


def compare(args):
    report = json.loads((args.pool/"recipe.json").read_text())
    folded = report["identity"]
    average = json.loads((args.run/"average.json").read_text())
    by_step = {str(m["step"]):m["weights_sha"] for m in folded["members"].values()}
    if (not folded.get("fixed_equal") or by_step!=average["source_sha"] or len(folded["members"])!=len(by_step)
            or pool.digest(args.pool/"val.parquet")!=report["val_sha"]):
        raise ValueError("Prediction averaging must use exactly the same checkpoints and weights")
    step = args.steps[-1]
    weight_scores = args.run/f"mean-{step}-val.parquet"
    receipt = json.loads(weight_scores.with_suffix(".json").read_text())
    if receipt["model_sha256"] != average["model_sha"] or receipt["prediction_sha256"] != pool.digest(weight_scores):
        raise ValueError("Unrecognized averaged model evaluation")
    waves = compare_files(args.raw,{"prediction_mean":args.pool/"val.parquet","weight_mean":weight_scores})
    result = dict(weights=average,models_pool_sha=report["model_sha"],waves=waves,
                  native= json.loads((args.run/f"validation-{step}.json").read_text())["waves"]["all"]["ndcg"])
    write_json(Path(__file__).with_name("long-average-"+"-".join(map(str,args.steps))+".json"),result)
    print(waves,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("build","compare"))
    p.add_argument("--steps",type=int,nargs="+",required=True)
    p.add_argument("--source",type=Path,default=Path(".cache/target040/graph192-601"))
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--pool",type=Path)
    p.add_argument("--raw",type=Path,default=Path(".cache/target040/raw/competition"))
    args=p.parse_args()
    if len(args.steps)<2 or any(b-a<train.AVERAGE_LENGTH for a,b in zip(args.steps,args.steps[1:])):
        p.error("Choose ordered, nonoverlapping SWA windows")
    if args.action=="compare" and args.pool is None:
        p.error("A fixed average of the same member forecasts is required")
    args.run.mkdir(parents=True,exist_ok=True)
    with (args.run/"average.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (build if args.action=="build" else compare)(args)
