"""Run matched continuation of all r02 weights on distinct and repeated production feeds."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from torch.nn import functional as F

from experiments.neural_fulltrain_20261117.compare import digest
from neural_data import FeedData, collate_feeds
from neural_model import HistoryRanker, ranking_loss
from neural_prepare import write_json
from neural_train import FIT_END, amp_dtype, predictions

SEEDS = (666, 42)
ARMS = ("wide", "repeat")
R_ONLY = "r_only"
BOUNDS = (0, 2, 4, 9, 19, 39, 79, 159)
ORIGINAL_UPDATES = {666: 49474, 42: 49477}
MAX_RETRIES = 8


def restore_model(archive, device):
    model = HistoryRanker(**archive["model_params"]).to(device)
    model.load_state_dict(archive["state_dict"])
    return model


def production_branch(archive, device):
    model = restore_model(archive, device)
    position = torch.nn.Embedding(len(BOUNDS) + 1, 1).to(device)
    position.load_state_dict(archive["position_bias_state"])
    optimizer = torch.optim.AdamW([{"params": model.parameters()}, {"params": position.parameters()}])
    optimizer.load_state_dict(deepcopy(archive["optimizer"]))
    return SimpleNamespace(model=model, position=position, optimizer=optimizer,
                           parameters=[*model.parameters(), *position.parameters()])


def randomized_branch(model):
    return SimpleNamespace(
        model=model, position=None, parameters=list(model.parameters()),
        optimizer=torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.01),
    )


def update_counter(optimizer):
    counters = {int(values["step"].item()) for values in optimizer.state.values()}
    if len(counters) != 1:
        raise ValueError(f"Optimizer parameter clocks differ: {counters}")
    return counters.pop()


def paired_batches(data, wide, repeat, device):
    a, b = (collate_feeds([data[int(index)] for index in indices]) for indices in (wide, repeat))
    aw, bw = (~a["candidate_padding"]).sum(1), (~b["candidate_padding"]).sum(1)
    if not torch.equal(aw, bw) or not torch.equal(a["target"].sum(1), b["target"].sum(1)):
        raise ValueError("Production batch widths or positive counts differ")
    common_history = max(a["history_padding"].shape[1], b["history_padding"].shape[1])
    for batch in (a, b):
        padding = common_history - batch["history_padding"].shape[1]
        if padding:
            for key in ("history_type", "history_category", "history_source"):
                batch[key] = F.pad(batch[key], (0, padding))
            batch["history_embeddings"] = F.pad(batch["history_embeddings"], (0, 0, 0, padding))
            batch["history_padding"] = F.pad(batch["history_padding"], (0, padding), value=True)
    return {arm: {key:value.to(device) for key,value in batch.items()}
            for arm,batch in zip(ARMS,(a,b),strict=True)}


class SynchronizedSteps:
    """Apply an update only after all branches have finite unscaled gradients."""

    def __init__(self, device, scaler_state=None):
        self.device = device
        self.dtype = amp_dtype(device)
        self.bounds = torch.tensor(BOUNDS, device=device)
        self.scaler = torch.amp.GradScaler("cuda") if self.dtype == torch.float16 else None
        if self.scaler and scaler_state:
            self.scaler.load_state_dict(scaler_state)
        self.successful = 0
        self.retries = 0

    def step(self, branches, batches):
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state() if self.device == "cuda" else None
        for attempt in range(MAX_RETRIES):
            norms, losses = [], {}
            for name, branch in branches.items():
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng)
                batch = batches[name]
                branch.optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device, enabled=self.device == "cuda", dtype=self.dtype):
                    score = branch.model(batch).float()
                    if branch.position is not None:
                        bins = torch.bucketize(batch["position"].contiguous(), self.bounds)
                        score = score + branch.position(bins).squeeze(-1)
                    loss = ranking_loss(score, batch["target"], batch["candidate_padding"], "listnet")
                losses[name] = loss.detach()
                if self.scaler:
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(branch.optimizer)
                else:
                    loss.backward()
                norms.append(torch.nn.utils.clip_grad_norm_(branch.parameters, 1.0))
            if torch.stack([*losses.values(), *norms]).isfinite().all().item():
                for branch in branches.values():
                    branch.optimizer.step()
                if self.scaler:
                    self.scaler.update()
                self.successful += 1
                return {name:float(loss) for name,loss in losses.items()}
            if self.scaler is None or not torch.stack(list(losses.values())).isfinite().all().item():
                raise FloatingPointError("Nonfinite paired loss or gradients at fixed precision")
            self.scaler.update(new_scale=self.scaler.get_scale() / 2)
            self.retries += 1
            print(json.dumps({"paired_overflow_step":self.successful, "retry":attempt+1,
                              "next_scale":self.scaler.get_scale()}), flush=True)
        raise FloatingPointError("Paired overflow retries exhausted")


def randomized_data(prepared, archive):
    data = FeedData(
        prepared / "val", features=prepared / "features/val",
        prior_table=prepared / "priors/item_priors.parquet",
        feature_names=archive["feature_names"], history_limit=archive["model_params"]["history_limit"],
    )
    data.set_normalization(archive["normalization"])
    timestamps, users = (data.feeds[key].to_numpy() for key in ("timestamp","user_id"))
    fit, held = timestamps <= FIT_END, timestamps > FIT_END
    eligible = np.flatnonzero(fit & ((users <= 0) | ~np.isin(users, users[held])))
    evaluation = np.flatnonzero(held)
    if (len(eligible), len(evaluation), int(np.diff(data.offsets)[evaluation].sum())) != (7533,6880,662210):
        raise ValueError("Randomized split changed")
    return data, eligible, evaluation


def train_production(archive, data, plan, device, seed):
    branches = {arm:production_branch(archive, device) for arm in ARMS}
    for branch in branches.values():
        branch.model.train()
        if update_counter(branch.optimizer) != ORIGINAL_UPDATES[seed]:
            raise ValueError("Unexpected starting production optimizer state")
    torch.set_rng_state(archive["torch_rng"])
    if device == "cuda":
        (rng, *_) = archive["cuda_rng"]
        torch.cuda.set_rng_state(rng)
    trainer = SynchronizedSteps(device, archive["scaler"])
    sums = {arm:0.0 for arm in ARMS}
    for wide, repeat in zip(plan["wide"],plan["repeat"],strict=True):
        loss = trainer.step(branches,paired_batches(data,wide,repeat,device))
        for arm in ARMS:
            sums[arm] += loss[arm]
        done = trainer.successful
        if done == 1 or done % 64 == 0 or done == len(plan["wide"]):
            print(json.dumps({"seed":seed,"phase":"production","successful":done,
                              "total":len(plan["wide"]),"overflow_retries":trainer.retries}),flush=True)
    stop = ORIGINAL_UPDATES[seed] + len(plan["wide"])
    if any(update_counter(branch.optimizer) != stop for branch in branches.values()):
        raise ValueError("Production did not apply the same full optimizer budget")
    return {arm:branch.model for arm,branch in branches.items()}, {
        "updates":trainer.successful, "overflow_retries":trainer.retries,
        "optimizer_step_end":stop, "mean_listnet":{arm:total/trainer.successful for arm,total in sums.items()},
    }


def train_randomized(models, data, eligible, seed, args, lr_multipliers=None):
    if lr_multipliers is not None and (
        set(lr_multipliers) != set(models)
        or any(not np.isfinite(value) or value <= 0 for value in lr_multipliers.values())
    ):
        raise ValueError("Provide a positive finite learning-rate multiplier per arm")
    branches = {name:randomized_branch(model) for name,model in models.items()}
    trainer = SynchronizedSteps(args.device)
    random = np.random.default_rng(seed)
    widths = np.diff(data.offsets)
    trace = []
    torch.manual_seed(seed)
    for model in models.values():
        model.train()
    for epoch in range(args.r_epochs):
        learning_rate = 0.00001 + 0.00009 * (1 + np.cos(np.pi * epoch / 20)) / 2
        rates = {
            name: float(learning_rate) * (1.0 if lr_multipliers is None else lr_multipliers[name])
            for name in branches
        }
        for name, branch in branches.items():
            branch.optimizer.param_groups[0]["lr"] = rates[name]
        shuffled = random.permutation(eligible)
        arr = shuffled[np.argsort(widths[shuffled] // 32,kind="stable")]
        batches = np.split(arr,np.arange(args.batch_size,len(arr),args.batch_size))
        sums = {name:0.0 for name in models}
        for i in random.permutation(len(batches)):
            batch = collate_feeds([data[int(index)] for index in batches[i]])
            moved = {key:value.to(args.device) for key,value in batch.items()}
            loss = trainer.step(branches, {name:moved for name in models})
            for name, value in loss.items():
                sums[name] += value
        row = {"epoch":epoch+1,"updates":len(batches),"learning_rate":float(learning_rate),
               "mean_listnet":{arm:total/len(batches) for arm,total in sums.items()}}
        if lr_multipliers is not None:
            row["lr"] = rates
        trace.append(row)
        print(json.dumps({"seed":seed,"phase":"randomized",**row}),flush=True)
    if any(update_counter(branch.optimizer) != trainer.successful for branch in branches.values()):
        raise ValueError("Randomized adaptation did not apply the same full optimizer budget")
    return {"updates":trainer.successful,"overflow_retries":trainer.retries,"epochs":trace}


def write_predictions(models, phase, data, held, directory, args):
    # Length-aware inference uses batches of 32 to fit long candidate lists.
    sizes, histories = np.diff(data.offsets)[held], np.diff(data.history_offsets)[held]
    selected = held[np.lexsort((sizes,histories//16))]
    inference = SimpleNamespace(batch_size=min(args.batch_size,32),device=args.device)
    hashes = {}
    for arm,model in models.items():
        output = directory / arm / f"validation-{phase}.parquet"
        output.parent.mkdir(parents=True,exist_ok=True)
        partial = output.with_suffix(".parquet.partial")
        frame = predictions(model,data,selected,inference).sort("feed_id","item_id")
        if len(frame) != 662210 or not frame["score"].is_finite().all():
            raise ValueError("Incomplete held prediction file")
        frame.write_parquet(partial)
        partial.replace(output)
        hashes[str(output.relative_to(directory))] = digest(output)
    return hashes


def finished(directory, name, inputs):
    path = directory / f"{name}.json"
    if not path.is_file():
        return None
    receipt = json.loads(path.read_text())
    if receipt["inputs"] != inputs or any(digest(directory / key) != value for key,value in receipt["files"].items()):
        raise ValueError(f"Inputs or saved stage changed for {path}")
    return receipt


def seed_run(args, seed, production, plan, randomized, eligible, held, archive):
    directory = args.output / f"seed-{seed}"
    directory.mkdir(parents=True,exist_ok=True)
    inputs = {
        "source_sha256":digest(args.r02 / f"seed-{seed}/pretrain-last.pt"),
        "runner_sha256":digest(__file__), "plan":plan["audit"], "r_epochs":args.r_epochs,
        "batch_size":args.batch_size, "training_dtype":str(amp_dtype(args.device)),
    }
    if receipt := finished(directory,"completed",inputs):
        print(json.dumps({"seed":seed,"phase":"already_complete"}),flush=True)
        return receipt
    p_receipt = finished(directory,"production",inputs)
    if p_receipt:
        models = {arm:restore_model({
            "model_params":archive["model_params"],
            "state_dict":torch.load(directory / arm / "production.pt",map_location="cpu",weights_only=True),
        },args.device) for arm in ARMS}
    else:
        models, p_trace = train_production(archive,production,plan,args.device,seed)
        p_files = write_predictions(models,"P",randomized,held,directory,args)
        for arm, model in models.items():
            checkpoint = directory / arm / "production.pt"
            temporary = checkpoint.with_suffix(".pt.partial")
            torch.save(model.state_dict(),temporary)
            temporary.replace(checkpoint)
            p_files[str(checkpoint.relative_to(directory))] = digest(checkpoint)
        p_receipt = {"inputs":inputs,"training":p_trace,"files":p_files}
        write_json(directory / "production.json",p_receipt)
    models[R_ONLY] = restore_model(archive,args.device)
    r_trace = train_randomized(models,randomized,eligible,seed,args)
    r_files = write_predictions(models,"R",randomized,held,directory,args)
    receipt = {"inputs":inputs,"production":p_receipt["training"],"randomized":r_trace,
               "files":{**p_receipt["files"],**r_files}}
    write_json(directory / "completed.json",receipt)
    return receipt


def run(args):
    from experiments.target_039.production_coverage.full_compare import evaluate_outputs
    from experiments.target_039.production_coverage.full_stage import stage

    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the configured pilot")
    archives = {seed:torch.load(args.r02 / f"seed-{seed}/pretrain-last.pt",map_location="cpu",weights_only=True)
                for seed in SEEDS}
    for seed, archive in archives.items():
        if (archive["pretrain_epoch"],archive["config"]["seed"],archive["config"]["loss"],
                len(archive["production"]["parts"])) != (1,seed,"listnet",512):
            raise ValueError("Expected the original full-production r02 optimizer archive")
    first = archives[SEEDS[0]]
    for key in ("model_params","feature_names","normalization"):
        if any(item[key] != first[key] for item in archives.values()):
            raise ValueError(f"Original seed caches must agree on {key}")
    part_names = json.loads(args.parts.read_text())
    if len(part_names) != 62 or len(set(part_names)) != 62:
        raise ValueError("Expected the preregistered 62 production shards")
    started = time.monotonic()
    state = {"state":"running","phase":"staging"}
    write_json(args.output / "coverage-execution.json",state)
    try:
        data, plans, stage_report = stage(
            args.archive,args.prepared,args.work,SEEDS,args.exposures,args.batch_size,
            feature_names=first["feature_names"],normalization=first["normalization"],part_names=part_names,
        )
        state.update(phase="training",staging=stage_report,seeds={})
        write_json(args.output / "coverage-execution.json",state)
        randomized, eligible, held = randomized_data(args.prepared,first)
        for seed in SEEDS:
            state["seeds"][seed] = seed_run(args,seed,data,plans[seed],randomized,eligible,held,archives[seed])
            write_json(args.output / "coverage-execution.json",state)
        state["phase"] = "evaluation"
        write_json(args.output / "coverage-execution.json",state)
        evaluate_outputs(args.output,args.prepared / "val",args.r02,args.sid,seeds=SEEDS)
        state.update(state="completed",phase="done",elapsed_seconds=time.monotonic()-started)
    except Exception as error:
        state.update(state="failed",error=f"{type(error).__name__}: {error}",elapsed_seconds=time.monotonic()-started)
        raise
    finally:
        write_json(args.output / "coverage-execution.json",state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive","prepared","r02","sid","parts","work","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--exposures",type=int,default=65536)
    parser.add_argument("--batch-size",type=int,default=64)
    parser.add_argument("--r-epochs",type=int,default=4)
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    args = parser.parse_args()
    if min(args.exposures,args.batch_size,args.r_epochs,args.threads) <= 0:
        parser.error("Training exposures, batch size, epochs and threads must be positive")
    run(args)
