"""Run a fixed real-data CPU screen of a from-scratch induced ranker and r02."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import polars as pl
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.neural_fulltrain_20261117.compare import KEYS, digest, ordinal, paired_bootstrap, per_feed_ndcg
from experiments.target_039.induced_ranker.model import InducedRanker
from experiments.target_039.terminal_mask.measure import (
    ABSOLUTE_BOUNDS, ANCHOR, FEATURES, R02, SID, SOURCE, VAL, load_data, load_production,
)
from neural_data import collate_feeds
from neural_model import HistoryRanker, ranking_loss
from neural_train import FIT_END, TUNE_END


SEED, BATCH, RCT_FEEDS = 666, 32, 2048
ARMS = ("dense", "induced")


def initialize(params):
    models = {}
    for name, architecture in zip(ARMS, (HistoryRanker, InducedRanker)):
        torch.manual_seed(SEED)
        models[name] = architecture(**params)
    dense, induced = (models[name].state_dict() for name in ARMS)
    shared = sorted(set(dense) & set(induced))
    if not shared or not all(torch.equal(dense[name], induced[name]) for name in shared):
        raise ValueError("Expected identical candidate/history projections and head initialization")
    return models, shared


def collate(data, indices):
    return collate_feeds([data[int(i)] for i in indices])


def batches_for(data, indices, seed):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(indices)
    width, h = np.diff(data.offsets)[indices], np.diff(data.history_offsets)[indices]
    # Limit shape bucketing to randomly drawn pools. Shuffle pooled batches
    # again before training so architecture arms see the exact same schedule.
    batches = []
    for start in range(0, len(indices), 1024):
        pool = indices[start:start+1024]
        w, lengths = width[start:start+len(pool)], h[start:start+len(pool)]
        ordered = pool[np.lexsort((lengths, w, lengths // 64))]
        batches.extend(ordered[i:i+BATCH] for i in range(0, len(ordered), BATCH))
    return [batches[i] for i in rng.permutation(len(batches))]


def parameter_hash(model):
    sha = hashlib.sha256()
    for name, value in model.state_dict().items():
        sha.update(name.encode())
        sha.update(value.detach().numpy().tobytes())
    return sha.hexdigest()


def loss_for(model, batch, bias=None):
    prediction = model(batch)
    if bias is not None:
        indices = torch.bucketize(batch["position"].contiguous(), torch.tensor(ABSOLUTE_BOUNDS))
        prediction = prediction + bias(indices).squeeze(-1)
    return ranking_loss(prediction, batch["target"], batch["candidate_padding"], "listnet")


def invariance(model, batch):
    model.eval()
    with torch.inference_mode():
        score = model(batch)
        perm = torch.randperm(score.shape[1], generator=torch.Generator().manual_seed(103))
        permuted = {
            key: (value[:, perm] if key.startswith("candidate_") else value)
            for key, value in batch.items()
        }
        height_mask, candidate_mask = batch["history_padding"], batch["candidate_padding"]
        padded = {
            **batch,
            "history_embeddings": batch["history_embeddings"] + 1000*height_mask[..., None],
            "candidate_embeddings": batch["candidate_embeddings"] + 1000*candidate_mask[..., None],
            "candidate_features": batch["candidate_features"] + 1000*candidate_mask[..., None],
        }
        empty = {key: (value[:, :0] if key.startswith("history_") else value) for key, value in batch.items()}
        score_permuted, score_padded, no_history = model(permuted), model(padded), model(empty)
        torch.testing.assert_close(score_permuted, score[:, perm], rtol=0, atol=3e-5)
        torch.testing.assert_close(score_padded, score, rtol=0, atol=3e-5)
        if not torch.isfinite(no_history).all() or not (score[candidate_mask] == 0).all():
            raise ValueError("Expected finite scores and zero output on padded candidates")
        return {
            "candidate_permutation_max_abs": float((score_permuted-score[:, perm]).abs().max()),
            "padding_perturbation_max_abs": float((score_padded-score).abs().max()),
            "empty_history_finite": True, "padded_score_zero": True,
        }


def timed_smoke(model, batch, repeats=3):
    model.train()
    details = {}
    history = batch["history_embeddings"].detach().clone().requires_grad_(True)
    smoke = {**batch, "history_embeddings": history}
    times = []
    for step in range(repeats+1):
        model.zero_grad(set_to_none=True)
        history.grad = None
        torch.manual_seed(SEED + step)
        started = time.perf_counter()
        loss = loss_for(model, smoke)
        loss.backward()
        if step:
            times.append(time.perf_counter()-started)
    details["forward_backward_seconds"] = times
    details["median_forward_backward_seconds"] = float(np.median(times))
    details["loss"] = float(loss.detach())
    details["finite_parameter_gradient_tensors"] = sum(
        p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters()
    )
    details["parameter_tensors"] = len(list(model.parameters()))
    if details["finite_parameter_gradient_tensors"] != details["parameter_tensors"]:
        raise ValueError("A model parameter is disconnected or received nonfinite gradient")
    old = history.grad[:, 32:].masked_fill(batch["history_padding"][:, 32:, None], 0.)
    details["old_history_input_max_abs_gradient"] = float(old.abs().max())
    if details["old_history_input_max_abs_gradient"] <= 0:
        raise ValueError("No backpropagation to old valid history")
    model.zero_grad(set_to_none=True)
    return details


def smoke(models, production, plan):
    c, h = np.diff(production.offsets), np.diff(production.history_offsets)
    ordered = sorted(plan, key=lambda indices: int(c[indices].max()+h[indices].max()))
    cases = {"median": ordered[len(ordered)//2], "long": ordered[-1]}
    result = {}
    for tag, indices in cases.items():
        batch = collate(production, indices)
        result[tag] = {
            "feeds": len(indices), "padded_candidate_width": batch["candidate_padding"].shape[1],
            "padded_history_width": batch["history_padding"].shape[1],
            "arms": {name: {**invariance(model, batch), **timed_smoke(model, batch)} for name, model in models.items()},
        }
    return result


def fit(models, data, schedule, stage):
    all_optimizers, all_bias = {}, {}
    base_lr = 0.0005 if stage == "production" else 0.0001
    for name, model in models.items():
        model.train()
        params = [{"params": model.parameters(), "lr": base_lr}]
        bias = None
        if stage == "production":
            bias = nn.Embedding(len(ABSOLUTE_BOUNDS)+1, 1)
            nn.init.zeros_(bias.weight)
            params.append({"params": bias.parameters(), "lr": 0.01})
        all_bias[name] = bias
        all_optimizers[name] = torch.optim.AdamW(params, weight_decay=.01)
    losses = {name: [] for name in models}
    times = {name: [] for name in models}
    started = time.monotonic()
    observed = []
    for step, indices in enumerate(schedule, 1):
        if len(indices) != BATCH:
            raise ValueError("Each scheduled optimizer step must contain exactly the prescribed batch")
        batch = collate(data, indices)
        observed.extend(data.feeds["feed_id"].to_numpy()[indices].tolist())
        for name, model in models.items():
            opt, bias = all_optimizers[name], all_bias[name]
            clock = time.perf_counter()
            torch.manual_seed(SEED + (0 if stage == "production" else 100000) + step)
            opt.zero_grad(set_to_none=True)
            loss = loss_for(model, batch, bias)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite matched ListNet loss")
            loss.backward()
            parameters = [p for g in opt.param_groups for p in g["params"]]
            nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            opt.step()
            losses[name].append(float(loss.detach()))
            times[name].append(time.perf_counter()-clock)
        if step % 16 == 0 or step == len(schedule):
            print(json.dumps({"phase": stage, "actual_joint_steps": step,
                              "median_step_sec": {j: float(np.median(t[-16:])) for j,t in times.items()},
                              "wall_seconds": round(time.monotonic()-started,2)}), flush=True)
    return {
        "stage": stage, "unique_feeds": len(set(observed)), "feed_occurrences": len(observed),
        "actual_optimizer_steps": len(schedule), "model_lr": base_lr,
        "feed_order_sha256": hashlib.sha256(np.asarray(observed,dtype="<i8").tobytes()).hexdigest(),
        "arm": {name: {"steps": len(losses[name]), "mean_listnet": float(np.mean(losses[name])),
                      "median_step_seconds": float(np.median(times[name])),
                      "optimizer_wall_s": float(np.sum(times[name])),
                      "mean_last_16_listnet": float(np.mean(losses[name][-16:]))} for name in models},
        "elapsed_s": time.monotonic()-started,
    }


def scores_for(models, data, indices, output):
    for model in models.values():
        model.eval()
    c, h = np.diff(data.offsets)[indices], np.diff(data.history_offsets)[indices]
    order = indices[np.lexsort((h, c, h//32))]
    values = {name: np.full(len(data.keys),np.nan,dtype=np.float32) for name in models}
    times = {name: [] for name in models}
    with torch.inference_mode():
        for i in range(0, len(order), BATCH):
            part = order[i:i+BATCH]
            batch = collate(data, part)
            rows = np.concatenate([np.arange(data.offsets[j],data.offsets[j+1]) for j in part])
            for name, model in models.items():
                clock = time.perf_counter()
                scores = model(batch)[~batch["candidate_padding"]].numpy()
                times[name].append(time.perf_counter()-clock)
                values[name][rows] = scores
            if i and i % 2048 == 0:
                print(json.dumps({"phase": "official_validation", "feeds": i}), flush=True)
    predicted = {}
    for name, array in values.items():
        frame = data.keys.with_columns(
            pl.Series("target", data.targets.numpy(), dtype=pl.Int8), pl.Series("score", array)
        ).filter(pl.col("score").is_finite()).sort(KEYS)
        if len(frame) != 662210 or frame["feed_id"].n_unique() != 6880:
            raise ValueError("Incomplete validation predictions")
        predicted[name]=frame
        frame.write_parquet(output / f"{name}-validation.parquet", compression="zstd")
    return predicted, {name: float(np.sum(v)) for name,v in times.items()}


def evaluate(data, predicted):
    ref = pl.read_parquet(R02).sort(KEYS)
    feed, item, target = (ref[k].to_numpy() for k in (*KEYS, "target"))
    ids, count = np.unique(feed, return_counts=True)
    meta = data.feeds.filter(pl.col("timestamp") > FIT_END).sort("feed_id")
    if not np.array_equal(ids, meta["feed_id"]):
        raise ValueError("Held out metadata changed")
    archived_rank = ordinal(feed,item,ref["score"].to_numpy())
    values = {"archive": per_feed_ndcg(feed,target,archived_rank)[1]}
    sid = pl.read_parquet(SID).sort("feed_id")
    np.testing.assert_array_equal(sid["feed_id"],ids)
    np.testing.assert_allclose(sid["r02"],values["archive"],rtol=0,atol=1e-12)
    gate = (51 <= count) & (count <= 119)
    values["incumbent"] = np.where(gate,sid["deployment_behavioral"],values["archive"])
    for name, frame in predicted.items():
        if not frame.select(*KEYS,"target").equals(ref.select(*KEYS,"target")):
            raise ValueError(f"Candidate or label mismatch in {name}")
        rank = ordinal(feed,item,frame["score"].to_numpy())
        values[name] = per_feed_ndcg(feed,target,rank)[1]
        blend = per_feed_ndcg(feed,target,ordinal(feed,item,3*archived_rank+rank))[1]
        values["blend_"+name] = blend
        values["preserve_sid_"+name] = np.where(gate,values["incumbent"],blend)
    validation = meta.with_columns(*(pl.Series(k,v) for k,v in values.items()))
    early = meta["timestamp"].to_numpy() <= TUNE_END
    user = meta["user_id"].to_numpy()
    groups = np.where(user>0,user,-ids.astype(np.int64)-1)
    comparisons = (
        ("induced","dense"), ("induced","archive"), ("dense","archive"),
        ("blend_induced","blend_dense"), ("blend_induced","archive"),
        ("preserve_sid_induced","preserve_sid_dense"), ("preserve_sid_induced","incumbent"),
    )
    if "induced16k" in predicted:
        comparisons += (
            ("induced16k","induced"), ("induced16k","dense"), ("induced16k","archive"),
            ("blend_induced16k","blend_induced"), ("blend_induced16k","blend_dense"),
            ("blend_induced16k","archive"),
            ("preserve_sid_induced16k","preserve_sid_induced"),
            ("preserve_sid_induced16k","preserve_sid_dense"), ("preserve_sid_induced16k","incumbent"),
        )
    if "induced65k" in predicted:
        comparisons += (
            ("induced65k","induced16k"), ("induced65k","induced"), ("induced65k","dense"),
            ("induced65k","archive"), ("blend_induced65k","archive"),
            ("blend_induced65k","blend_induced16k"),
            ("preserve_sid_induced65k","incumbent"), ("preserve_sid_induced65k","preserve_sid_induced16k"),
        )
    summary = {
        name: {"feeds": int(mask.sum()),"ndcg": {k:float(v[mask].mean()) for k,v in values.items()},
               "paired": {f"{a}_vs_{b}":paired_bootstrap((values[a]-values[b])[mask],groups[mask])
                          for a,b in comparisons}}
        for name,mask in (("early",early),("late",~early))
    }
    return summary, validation


def prepare_run(output, threads, per_part):
    if not 1 <= threads <= 5:
        raise ValueError("CPU thread count must be between one and five")
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    started = time.monotonic()
    output.mkdir(parents=True,exist_ok=False)
    # Metadata and feature names only. Neither arm loads the saved weights.
    archive = torch.load(ANCHOR,map_location="cpu",weights_only=True)
    config = {k: archive[k] for k in ("model_params","feature_names","normalization")}
    del archive
    with TemporaryDirectory(prefix="avito-inducing-production-") as scratch:
        production, sources = load_production(config, Path(scratch), per_part)
    val = load_data(VAL, FEATURES, config)
    timestamp = val.feeds["timestamp"].to_numpy()
    early_indices, evaluation = np.flatnonzero(timestamp <= FIT_END), np.flatnonzero(timestamp > FIT_END)
    if (len(early_indices),len(evaluation),len(production)) != (7543,6880,4 * per_part):
        raise ValueError("Unexpected matched source or holdout coverage")
    if production.feeds["timestamp"].max() >= timestamp.min() or production.positions is None or val.positions is not None:
        raise ValueError("Expected original production and randomized input contracts")
    rct = np.random.default_rng(SEED).choice(early_indices,RCT_FEEDS,replace=False)
    normalization = val.fit_normalization(rct)
    production.set_normalization(normalization)
    p_step = batches_for(production,np.arange(len(production)),SEED)
    r_step = batches_for(val,rct,SEED+1)
    return started, config, sources, production, val, evaluation, normalization, p_step, r_step


def run(output, threads):
    started, config, sources, production, val, evaluation, _, p_step, r_step = prepare_run(output, threads, 1024)
    models,shared = initialize(config["model_params"])
    initial_hash = {name:parameter_hash(m) for name,m in models.items()}
    params = {name:sum(p.numel() for p in m.parameters()) for name,m in models.items()}
    checks = smoke(models,production,p_step)
    if any(parameter_hash(m) != initial_hash[name] for name,m in models.items()):
        raise ValueError("Smoke must leave production initialization untouched")
    (output/"smoke.json").write_text(json.dumps(checks,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"phase": "smoke_complete", "params": params,
                      "cases": {k:{key:v for key,v in row.items() if key != "arms"} for k,row in checks.items()},
                      "seconds":time.monotonic()-started}),flush=True)
    p = fit(models,production,p_step,"production")
    r = fit(models,val,r_step,"randomized")
    if (p["actual_optimizer_steps"],r["actual_optimizer_steps"],p["unique_feeds"],r["unique_feeds"]) != (128,64,4096,2048):
        raise ValueError("Actual fit did not match the fixed source budgets")
    del production
    predictions, times = scores_for(models,val,evaluation,output)
    validation, per = evaluate(val,predictions)
    per.write_parquet(output/"per-feed.parquet",compression="zstd")
    result = {
        "state": "completed", "hardware": "CPU FP32", "torch_threads":threads,
        "initial_seed":SEED,"trained_from_scratch":True,"initial_parameter_hashes":initial_hash,
        "final_parameter_hashes":{name:parameter_hash(m) for name,m in models.items()},
        "parameters":params,"common_initial_tensors":shared, "original_configuration_sha256":digest(ANCHOR),
        "normalization_source":"The same 2048 randomized fit feeds for both arms",
        "production_shards":sources,"batch_size":BATCH,"training":{"production":p,"randomized":r},
        "smoke":checks,"validation_forward_elapsed_s":times,"validation":validation,
        "prediction_sha256":{name:digest(output/f"{name}-validation.parquet") for name in ARMS},
        "elapsed_s":time.monotonic()-started,
    }
    (output/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"state":result["state"],"scores":{k:x["ndcg"] for k,x in validation.items()},
                      "elapsed_s":result["elapsed_s"]}),flush=True)


def verify_nested_feeds(production, sources):
    nested = set()
    present = set(production.feeds["feed_id"].to_list())
    for file in sources:
        ids = pl.read_parquet(SOURCE/"impressions"/file, columns=["feed_id"]).sort(
            pl.col("feed_id").hash(seed=SEED), "feed_id"
        )["feed_id"]
        lower, upper = set(ids.head(1024)), set(ids.head(4096))
        if not lower <= upper or not upper <= present or len(upper) != 4096:
            raise ValueError(f"Fixed nested production sample changed in {file}")
        nested.update(lower)
    if len(nested) != 4096 or len(present) != 16384:
        raise ValueError("Nested production volumes must contain exact unique official feed IDs")
    return {name: hashlib.sha256(np.asarray(sorted(items),dtype="<i8").tobytes()).hexdigest()
            for name,items in (("fit4096",nested),("fit16384",present))}


def run_volume(output, baseline, threads):
    original = json.loads((baseline/"report.json").read_text())
    old_predictions = {}
    for arm in ARMS:
        file = baseline/f"{arm}-validation.parquet"
        if digest(file) != original["prediction_sha256"][arm]:
            raise ValueError(f"Previous raw predictions changed in arm {arm}")
        old_predictions[arm] = pl.read_parquet(file).sort(KEYS)
    started, config, sources, production, val, evaluation, normalization, p_step, r_step = prepare_run(
        output, threads, 4096,
    )
    if original["state"] != "completed" or original["production_shards"] != sources or not original["trained_from_scratch"]:
        raise ValueError("Expected the exact from-scratch 4096-feed matched reference")
    membership = verify_nested_feeds(production,sources)
    torch.manual_seed(SEED)
    model = InducedRanker(**config["model_params"])
    initial = parameter_hash(model)
    if initial != original["initial_parameter_hashes"]["induced"]:
        raise ValueError("Expanded model must start from the same exact initial weights")
    print(json.dumps({"phase": "nested_membership_passed","production_feeds":len(production),"R_feeds":RCT_FEEDS,
                      "seconds":time.monotonic()-started}),flush=True)
    models = {"induced16k":model}
    p, r = fit(models,production,p_step,"production"), fit(models,val,r_step,"randomized")
    if ((p["actual_optimizer_steps"],r["actual_optimizer_steps"],p["unique_feeds"],r["unique_feeds"])
        != (512,64,16384,2048) or r["feed_order_sha256"] != original["training"]["randomized"]["feed_order_sha256"]):
        raise ValueError("Expanded pilot changed the fixed randomized fit or production budget")
    del production
    predicted, times = scores_for(models,val,evaluation,output)
    validation, per = evaluate(val,old_predictions | predicted)
    per.write_parquet(output/"per-feed.parquet",compression="zstd")
    result = {
        "state":"completed","hardware":"CPU FP32","torch_threads":threads,"initial_seed":SEED,
        "trained_from_scratch":True,"initial_parameter_sha256":initial,"final_parameter_sha256":parameter_hash(model),
        "parameters":sum(p.numel() for p in model.parameters()),"production_shards":sources,
        "baseline_report_sha256":digest(baseline/"report.json"),"nested_production_ids_sha256":membership,
        "fixed_randomized_order_matches_primary":True,"batch_size":BATCH,
        "normalization_sha256":hashlib.sha256(json.dumps(normalization,sort_keys=True).encode()).hexdigest(),
        "training":{"production":p,"randomized":r},"validation_forward_elapsed_s":times,
        "prediction_sha256":digest(output/"induced16k-validation.parquet"),"validation":validation,
        "elapsed_s":time.monotonic()-started,
    }
    (output/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"state":result["state"],"scores":{k:x["ndcg"] for k,x in validation.items()},
                      "elapsed_s":result["elapsed_s"]}),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--threads",type=int,default=5)
    parser.add_argument("--volume-from",type=Path,help="Completed primary 4096-feed run to audit and use as references")
    args = parser.parse_args()
    if args.volume_from is None:
        run(args.output,args.threads)
    else:
        run_volume(args.output,args.volume_from,args.threads)
