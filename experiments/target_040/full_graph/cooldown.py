"""Fork a saved training state to compare learning-rate decay or larger gradient batches."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
from time import monotonic, sleep

import numpy as np
import polars as pl
import torch
from neural_prepare import write_json

from experiments.target_039.large_signal_search.retrieved_history_ranker import domain, muon
from experiments.target_039.large_signal_search.retrieved_history_ranker import train as source
from .. import validation
from ..swing.measure import ndcg, offsets
from . import pool, train

START = 512
END = 640
MILESTONES = (544,576,640)
PARENT = Path(".cache/target040/graph192-601")


def parent_progress(run):
    return json.loads((run/"progress.json").read_text())


def capture(args):
    for step in (args.start,*args.milestones):
        dest = args.parent/f"resume-{step}.pt"
        while not dest.exists():
            n = parent_progress(args.parent)["shards"]
            if n < step:
                sleep(2)
                continue
            if n != step:
                raise ValueError(f"Original optimizer state {step} has passed its capture window")
            os.link(args.parent/"resume.pt",dest)
        state = torch.load(dest,map_location="cpu",weights_only=True)
        if len(state["records"]) != step or state["records"][-1]["step"] != step:
            raise ValueError("Linked a different plateau step")
        if not (args.parent/f"mean-{step}.pt").exists():
            train.save_mean(args.parent,step,state["recipe_id"])
        write_json(args.parent/f"capture-{step}.json",dict(step=step,updates=state["steps"],
                   resume_sha=train.digest(dest),average_sha=train.digest(args.parent/f"mean-{step}.pt")))
        print("captured",step,state["steps"],flush=True)
        del state


def fit(args):
    parent_cfg = json.loads((args.parent/"config.json").read_text())
    saved = json.loads((args.parent/f"capture-{args.start}.json").read_text())
    parent_file = args.parent/f"resume-{args.start}.pt"
    if train.digest(parent_file) != saved["resume_sha"]:
        raise ValueError("Initial optimizer or model weights have changed")
    args.run.mkdir(parents=True,exist_ok=True)
    for k in ("seed","width","microbatch","epochs"):
        setattr(args,k,parent_cfg[k])
    args.normalization = "independent"
    data = train.Data(args)
    plan = data.schedule(args.epochs)
    if (plan != parent_cfg["plan"] or data.donors.signature != parent_cfg["graph_sha"] or
            hashlib.sha256(data.excluded.tobytes()).hexdigest() != parent_cfg["excluded_sha"]):
        raise ValueError("Parent and branch do not share the same features, buyers or order")
    cfg = dict(**parent_cfg,start_state_sha=saved["resume_sha"],auxiliary_schedule="parent",physical_batches="parent")
    decay = args.experiment=="decay"
    if decay:
        cfg.update(decay_start=args.start,decay_end=args.end,uniform_end_fraction=.03)
    else:
        cfg.update(groups_per_update=2,logical_feeds=2*source.EFFECTIVE_BATCH,branch_start=args.start,branch_end=args.end)
    identity = hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    model = train.make_model(args.width,args.seed,args.device)
    opts = muon.make_optimizers(model)
    resume = args.run/"resume.pt"
    if resume.exists():
        records, steps = train.restore(resume,identity,model,opts)
    else:
        records,steps = train.restore(parent_file,parent_progress(args.parent)["recipe_id"],model,opts)
        if len(records) != args.start or steps != saved["updates"]:
            raise ValueError("The fork does not start at the stated plateau endpoint")
        write_json(args.run/"config.json",cfg)
    measurement = train.make_model(args.width,args.seed,args.device)
    if not decay and args.device=="cuda":
        opts[1].step = train.PlateauMuon(opts[1]).step
    for step in args.milestones:
        if step <= len(records) and not (args.run/f"validation-{step}.json").exists():
            train.score(args,measurement,data,step)
    actual = []
    for j in range(len(records),min(args.stop,args.end)):
        if j >= len(actual):
            while parent_progress(args.parent)["shards"] <= j:
                sleep(2)
            actual = torch.load(args.parent/"resume.pt",map_location="cpu",weights_only=True)["records"]
        control = actual[j]
        if control["shard"] != plan[j]:
            raise ValueError("Source batch order differs from its live plateau control")
        started = monotonic()
        s,block,bank,bound = data.prepare(model,"train",plan[j])
        p = data.exploration(s)
        ids = np.flatnonzero(~np.isin(s.uid,data.excluded))
        budget = tuple(control["physical_budget"])
        before = steps
        groups = 1 if decay else 2
        steps,count,loss = source.learn_shard(bound,opts,steps,j,len(plan),s,block,bank,p,ids,args,
                        physical_budget=budget,decay_interval=(args.start,args.end) if decay else None,groups_per_update=groups)
        parent_steps = control["updates"]-actual[j-1]["updates"]
        expected_steps = (parent_steps+groups-1)//groups
        rows = int(s.size[ids].sum())
        if count!=control["feeds"] or rows!=control["rows"] or steps-before!=expected_steps:
            raise ValueError("Optimizer batch counts or examples differ from the paired experiment")
        row = dict(step=j+1,shard=plan[j],feeds=count,rows=rows,updates=steps,
                   physical_budget=budget,click_loss=loss,seconds=round(monotonic()-started,3))
        records.append(row)
        del block,bank,bound
        train.publish_window(model,args,j+1,identity)
        train.atomic_save(resume,dict(recipe_id=identity,steps=steps,records=records,model=model.state_dict(),
                                      opts=[opt.state_dict() for opt in opts]))
        write_json(args.run/"progress.json",dict(shards=j+1,branch_shards=j+1-args.start,updates=steps,latest=row))
        print("branch",j+1,flush=True)
        if j+1 in args.milestones:
            train.score(args,measurement,data,j+1)


@torch.inference_mode()
def compare(args):
    """Score both forks with the same candidate tensors, padding and numerical precision."""
    baseline = json.loads((args.parent/"config.json").read_text())
    branch = json.loads((args.run/"config.json").read_text())
    capture = json.loads((args.parent/f"capture-{args.start}.json").read_text())
    if (any(branch.get(k)!=v for k,v in baseline.items()) or branch["start_state_sha"]!=capture["resume_sha"] or
            train.digest(args.parent/f"resume-{args.start}.pt")!=capture["resume_sha"]):
        raise ValueError("Compared branches have different initialization or data")
    data = train.Data(args)
    if data.donors.signature!=baseline["graph_sha"] or hashlib.sha256(data.excluded.tobytes()).hexdigest()!=baseline["excluded_sha"]:
        raise ValueError("Validation graph or buyer exclusions changed")
    models, weights, receipts = {}, {}, {}
    for name,folder in (("parent",args.parent),(args.experiment,args.run)):
        model = train.make_model(baseline["width"],baseline["seed"],args.device).eval()
        path = folder/f"mean-{args.step}.pt"
        state = torch.load(path,map_location="cpu",weights_only=True)
        recipe = hashlib.sha256(json.dumps(json.loads((folder/"config.json").read_text()),sort_keys=True).encode()).hexdigest()
        if (state["step"],state["window"],state["recipe_id"])!=(args.step,train.AVERAGE_LENGTH,recipe):
            raise ValueError("Checkpoint differs from the paired SWA window")
        model.load_state_dict(state["model"])
        models[name],weights[name] = model,train.digest(path)
        resume_file = folder/(f"resume-{args.step}.pt" if name=="parent" else "resume.pt")
        roster = torch.load(resume_file,map_location="cpu",weights_only=True)
        if roster["recipe_id"]!=recipe or len(roster["records"])<args.step:
            raise ValueError("Incomplete optimizer history")
        receipts[name] = roster["records"][args.start:args.step]
        del roster
    fields = ("step","shard","feeds","rows","physical_budget")
    examples = [[{k:r[k] for k in fields} for r in records] for records in receipts.values()]
    if examples[0]!=examples[1]:
        raise ValueError("Branches observed different training data or physical batches")
    parts = []
    for part in range(len(data.files["val"])):
        shard,block,bank,bound = data.prepare(models["parent"],"val",part)
        scores = {name:np.full(len(shard.iid),np.nan,"f4") for name in models}
        for ids in source.batches(shard,np.arange(len(shard)),args.microbatch,np.random.default_rng(42),False):
            batch = train.inputs.convert(block,ids,bank)
            dense = bound.dense_features(batch)
            mask = batch.candidate_mask
            rows = batch.candidate_row[mask].cpu().numpy()
            with torch.autocast(args.device,dtype=torch.bfloat16):
                for name,model in models.items():
                    scores[name][rows] = model(batch,dense)[mask].float().cpu().numpy()
        if any(not np.isfinite(values).all() for values in scores.values()):
            raise ValueError("Invalid or missing paired predictions")
        parts.append(pl.DataFrame(dict(feed_id=np.repeat(shard.feed,shard.size),item_id=shard.iid,
            user_id=np.repeat(shard.uid,shard.size),**scores)))
    table = pl.concat(parts).sort(pool.KEYS)
    labels = validation.read_labels(args.raw).sort(pool.KEYS)
    if not table.select(pool.KEYS).equals(labels.select(pool.KEYS)) or table.select(pool.KEYS).is_duplicated().any():
        raise ValueError("Forecasts do not cover the official candidates exactly")
    f,u = table["feed_id"].to_numpy(),table["user_id"].to_numpy()
    y,t = labels["target"].to_numpy(),labels["timestamp"].to_numpy()
    start,_ = offsets(f)
    result = {k:ndcg(f,y,table[k].to_numpy()) for k in models}
    waves = {}
    for name,mask in (("all",np.ones(len(start),bool)),("early",(t[start]>validation.FIT_END)&(t[start]<=validation.TUNE_END)),
                      ("late",t[start]>validation.TUNE_END)):
        if int(mask.sum())!=validation.EXPECTED[name][0]:
            raise ValueError("Incomplete paired validation wave")
        waves[name] = dict(ndcg={k:float(v[mask].mean()) for k,v in result.items()},
            paired=pool.pair(result[args.experiment][mask],result["parent"][mask],u[start][mask],f[start][mask]))
    report = dict(weights=weights,start_state=capture["resume_sha"],microbatch=args.microbatch,
                  train_shards=len(examples[0]),train_feeds=sum(r["feeds"] for r in examples[0]),
                  train_rows=sum(r["rows"] for r in examples[0]),wave_rows=len(table),step=args.step,
                  optimizer_updates={k:r[-1]["updates"]-capture["updates"] for k,r in receipts.items()},waves=waves)
    write_json(train.HERE/f"paired-{args.experiment}-{args.step}.json",report)
    print(waves,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["capture","train","compare"])
    p.add_argument("--experiment",choices=("decay","batch256"),default="decay")
    p.add_argument("--parent",type=Path,default=PARENT)
    p.add_argument("--raw",type=Path,default=Path(".cache/target040/raw/competition"))
    p.add_argument("--donors",type=Path,default=Path(".cache/target040/donors"))
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--stop",type=int)
    p.add_argument("--step",type=int,help="Saved SWA endpoint for paired evaluation")
    p.add_argument("--microbatch",type=int,default=20,help="Fixed evaluation batch size for both branches")
    p.add_argument("--cuda-memory-gib",type=float,default=3.9)
    args=p.parse_args()
    args.start,args.end,args.milestones = (START,END,MILESTONES) if args.experiment=="decay" else (640,768,(672,704,768))
    if args.action=="compare" and (args.step not in args.milestones or args.microbatch<1):
        p.error("Use a saved branch milestone and a positive comparison batch size")
    args.stop = args.end if args.stop is None else args.stop
    tag = "cooldown" if args.experiment=="decay" else "batch256"
    args.run=args.parent/f"{tag}-{args.start}-{args.end}"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if args.action != "capture" and args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.,args.cuda_memory_gib*2**30/torch.cuda.get_device_properties(0).total_memory))
    domain.CACHE=args.donors/"policy"
    with (args.parent/(tag+"-"+args.action+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        {"capture":capture,"train":fit,"compare":compare}[args.action](args)
