"""Equal-z pooling of graph-trained seeds 42 and 666 at the same train milestone."""
import argparse
import fcntl
import hashlib
import json

import numpy as np
import polars as pl
import torch

from . import continue_graph as cg, pair
from .. import evaluate as ev, seed_pool, train

SEEDS = (42,666)
WORK = train.WORK/"collab_input"/"seed-pools"


def verify_rows(records, plan, step):
    if len(records)!=step-pair.START:
        raise ValueError("Graph training horizon differs from the requested step")
    steps=pair.SOURCE_STEPS
    result=[]
    for j,row in enumerate(records,pair.START):
        steps+=(row["visits"]+train.EFFECTIVE_BATCH-1)//train.EFFECTIVE_BATCH
        if (row["index"]!=j+1 or row["part"]!=plan[j] or row["steps"]!=steps or row["visits"]<1
                or row["candidates"]<row["visits"]):
            raise ValueError("Graph training steps or roster differ")
        result.append((row["index"],row["part"],row["steps"],row["visits"],row["candidates"]))
    return result


def member(seed,step,plan):
    source_path=train.WORK/f"full-retrieval-muon{seed}"/"64.pt"
    source_sha=ev.sha(source_path)
    source=torch.load(source_path,map_location="cpu",weights_only=True)
    if (source["index"]!=64 or source["config"]["seed"]!=seed or source["config"]["objective"]!="click+order/independent"
            or not np.array_equal(source["config"]["plan"],plan) or source["config"]["microbatch"]!=128):
        raise ValueError("Graph lineage requires the matching independent source at 64")
    records=[]
    if seed==42:
        original=pair.WORK/"paired.pt"
        if ev.sha(original)!=cg.PAIRED_SHA or source_sha!=pair.SOURCE_SHA:
            raise ValueError("Unexpected seed-42 paired or pre-graph anchor")
        state=torch.load(original,map_location="cpu",weights_only=True)
        if state["recipe"]["source_sha"]!=source_sha:
            raise ValueError("Paired checkpoint source SHA differs")
        records=state["records"]
        initial_sha=cg.PAIRED_SHA
        origin_index=80
    elif seed==666:
        initial_sha=source_sha
        origin_index=64
    else:
        raise ValueError("Expected seed 42 or 666")
    if (seed,step)==(42,80):
        checkpoint=original
        model=state["models"]["real"]
        config=state["recipe"]["model_config"]
    else:
        checkpoint=cg.job_for(seed)/f"{step}.pt"
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        recipe=state["recipe"]
        if (state["index"]!=step or recipe["origin_sha"]!=initial_sha or recipe["origin_index"]!=origin_index
                or recipe["seed"]!=seed or recipe["order_seed"]!=42 or recipe["normalization"]!="independent"
                or recipe["microbatch"]!=128 or recipe["total_shards"]!=len(plan)):
            raise ValueError("Graph milestone has another seed or training recipe")
        records=[*records,*state["records"]]
        model=state["model"]
        config=recipe["model_config"]
    covered=verify_rows(records,plan,step)
    if len(model["dense_mean"])!=97:
        raise ValueError("Expected a 97-input graph source")
    signature=dict(training_horizon=covered,model_config=config,shapes={k:list(v.shape) for k,v in model.items()})
    return dict(seed=seed, step=step, milestone_sha=ev.sha(checkpoint),source_at_64_sha=source_sha), signature


def evidence(step):
    plan=cg.schedule()
    a,sa=member(42,step,plan)
    b,sb=member(666,step,plan)
    if sa!=sb or a["milestone_sha"]==b["milestone_sha"] or a["source_at_64_sha"]==b["source_at_64_sha"]:
        raise ValueError("A comparable pool requires distinct seeds, identical graph exposure and the same model")
    digest=hashlib.sha256(json.dumps(sa,sort_keys=True).encode()).hexdigest()
    return dict(members=[a,b], budget_and_architecture_sha=digest, graph_steps=sa["training_horizon"][-1][2],
                seed_weights=[.5,.5])


def forecast(info,variant,split,args):
    seed,step=info["seed"],info["step"]
    if (seed,step,variant,split)==(42,80,"source","val"):
        path=pair.WORK/"real-val.parquet"
        report=json.loads((pair.HERE/"paired-results.json").read_text())
        if report["checkpoint_sha"]!=info["milestone_sha"] or ev.sha(path)!=report["predictions"]["real"]:
            raise ValueError("Paired seed-42 anchor forecast changed")
        return path,dict(source_sha=info["milestone_sha"],forecast_sha=report["predictions"]["real"])
    folder=cg.job_for(seed)
    if variant=="source":
        path=train.PRED/f"{cg.tag(seed)}-{step}-{split}.parquet"
        note=folder/f"{step}-{split}-source.json"
    else:
        path=train.PRED/f"{cg.tag(seed)}-ft50-{step}-{split}.parquet"
        note=folder/f"{step}-{split}-ft50.json"
    if path.exists() and note.exists():
        record=json.loads(note.read_text())
    else:
        path,record=cg.predictions(seed,step,args,split,variant)
    if record["source_sha"]!=info["milestone_sha"] or record["forecast_sha"]!=ev.sha(path):
        raise ValueError("Member forecast is unbound to the specified graph checkpoint")
    if variant=="ft50":
        ft=folder/f"{step}-ft.pt"
        pure=train.PRED/f"{cg.tag(seed)}-{step}-{split}.parquet"
        tuned=train.PRED/f"{cg.tag(seed)}-ftonly-{step}-{split}.parquet"
        if (record["weight"]!=.5 or record["adapted_sha"]!=ev.sha(ft) or record["source_forecast_sha"]!=ev.sha(pure)
                or record["adapted_forecast_sha"]!=ev.sha(tuned)):
            raise ValueError("Unexpected source/adapted constituent of graph FT50")
        state=torch.load(ft,map_location="cpu",weights_only=True)
        if state["fit_sha"]!=record["fit_sha"] or state["source_sha"]!=record["source_sha"]:
            raise ValueError("Protected adapter fit roster or source changed")
    return path,record


def pool_files(paths,split,destination):
    keys,offsets=seed_pool.canonical(split)
    values={seed:ev.keyed_scores(path,keys) for seed,path in paths.items()}
    if set(values)!=set(SEEDS) or np.array_equal(values[42],values[666]):
        raise ValueError("Expected two distinct member forecasts")
    feed=keys["feed_id"].to_numpy()
    scores=((seed_pool.member_values(values[42],feed,offsets,"z")
             +seed_pool.member_values(values[666],feed,offsets,"z"))*.5).astype("f4")
    seed_pool.publish(keys.with_columns(pl.Series("score",scores)),destination,split,keys)
    return keys,offsets,scores,values


def pool_split(provenance,variant,split,args,label):
    files,receipts={},{}
    for info in provenance["members"]:
        seed=info["seed"]
        files[seed],receipts[str(seed)]=forecast(info,variant,split,args)
    if variant=="ft50" and receipts["42"]["fit_sha"]!=receipts["666"]["fit_sha"]:
        raise ValueError("Two adapted seeds used different protected fit groups")
    path=WORK/f"{label}-{split}.parquet"
    arrays=pool_files(files,split,path)
    return path,dict(model_lineage=provenance,variant=variant,split=split,forecasts=receipts,pooled_sha=ev.sha(path)),arrays


def freeze(path,proof,out):
    result=ev.score_validation(path,cal_only=True)
    selection=dict(provenance=proof, selected_weight=result["selected_weight"], grid=result["calibration_grid"],
                   cal_curve=result["calibration_full_ndcg"], val_data_sha=result["validation_sha256"],
                   parent_sha=result["parent_sha256"], cal_feeds=result["waves"]["cal"]["feeds"])
    if out.is_file() and json.loads(out.read_text())!=selection:
        raise ValueError("An earlier calibration pass used another pool or objective")
    if not out.exists():
        ev.write_report(out,selection)
    return selection


def run(args):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if args.cuda_memory_gib:
        if args.device!="cuda" or args.cuda_memory_gib<=0:
            raise ValueError("A positive GPU cap requires CUDA")
        total=torch.cuda.get_device_properties(args.device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.,args.cuda_memory_gib*2**30/total))
    label=f"graph-pool-42-666-{args.step}-{args.variant}"
    WORK.mkdir(parents=True,exist_ok=True)
    with (WORK/f"{label}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        proof=evidence(args.step)
        val,vproof,arrays=pool_split(proof,args.variant,"val",args,label)
        frozen=freeze(val,vproof,pair.HERE/f"{label}-calibration.json")
        if args.stage=="calibrate":
            print(label,"calibration weight",frozen["selected_weight"],flush=True)
            return
        result=ev.score_validation(val)
        if result["selected_weight"]!=frozen["selected_weight"] or result["calibration_full_ndcg"]!=frozen["cal_curve"]:
            raise ValueError("External evaluation changed the frozen parent weight")
        keys,off,scores,members=arrays
        result["pool_provenance"]=vproof
        result["per_seed"]=seed_pool.incremental_ndcg(scores,members,keys,off,True)
        result["calibration_record_sha"]=ev.sha(pair.HERE/f"{label}-calibration.json")
        out=pair.HERE/f"{label}-metrics.json"
        ev.write_report(out,result)
        print(label, result["selected_weight"],result["eligible"],
              [result["waves"][w]["selected_vs_parent"]["delta"] for w in ("early","late")],flush=True)
        if args.stage=="release" and result["eligible"]:
            test,testproof,_=pool_split(proof,args.variant,"test",args,label)
            for seed in SEEDS:
                v,t=(p["forecasts"][str(seed)] for p in (vproof,testproof))
                if v["source_sha"]!=t["source_sha"] or v.get("adapted_sha")!=t.get("adapted_sha"):
                    raise ValueError("Test checkpoint differs from calibrated validation checkpoint")
            result["release"]=ev.build_test(test,pair.HERE/f"submission-{label}.parquet",frozen["selected_weight"])
            result["release"]["test_pool_provenance"]=testproof
            ev.write_report(out,result)
            print(result["release"]["path"],flush=True)
        if args.stage == "release" and args.variant == "source" and args.step >= 256:
            from . import milestone_candidate
            milestone_candidate.select(args, result)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--step",type=int,required=True,choices=cg.CHECKPOINTS)
    cli.add_argument("--variant",choices=("source","ft50"),default="source")
    cli.add_argument("--stage",choices=("calibrate","validate","release"),default="validate")
    cli.add_argument("--device",choices=("cuda","cpu"),default="cuda",help="Only used when missing member forecasts need inference")
    cli.add_argument("--bank-mode",choices=("mmap","device"),default="mmap")
    cli.add_argument("--microbatch",type=int,default=64)
    cli.add_argument("--cuda-memory-gib",type=float)
    from ..gpu_queue import lease
    args = cli.parse_args()
    with lease(args.device):
        run(args)
