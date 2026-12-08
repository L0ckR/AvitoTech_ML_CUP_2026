"""Resume the release's ranker loop after a complete optimizer step, including its holdout selection."""
import hashlib
import inspect
import json
from pathlib import Path
import time

import numpy as np
import torch
from avito_ranker.paths import recipe_dir
from avito_ranker.training import train
from .storage import digest

TRAINER_SHA = "eecd198675d678b8a0c5b8b05114c025cf9b2517c79b2258993f158e85c5460e"


class EndSegment(Exception):
    """The latest complete optimization and evaluation state has been written."""


def plan_sha(batches):
    sha=hashlib.sha256()
    for batch in batches:
        sha.update(len(batch).to_bytes(8,"little"))
        sha.update(memoryview(np.ascontiguousarray(batch,dtype="<i8")).cast("B"))
    return sha.hexdigest()


def teacher_schedules():
    """Identify all unaltered batch sequences needed by the twelve release-script teachers."""
    import tomllib
    result={}
    unique={}
    for name in ("teacher_hard_label","teacher_hard_label_popularity_light"):
        file=recipe_dir()/(name+".toml")
        recipe=train.TrainingRecipe.read(file)
        for member in tomllib.loads(file.read_text())["record"]["members"]:
            seed=int(member.rsplit("_s",1)[1])
            key=(seed,recipe.epochs,recipe.max_candidates,recipe.max_feeds,recipe.holdout_feeds,recipe.select_from_step)
            if key not in unique:
                plan=train.plan_run(recipe,seed)
                first_epoch=np.concatenate(plan.plan[:plan.steps_per_epoch])
                if not np.array_equal(np.sort(first_epoch),plan.feeds) or np.intersect1d(plan.holdout,plan.feeds).size:
                    raise ValueError(f"Incomplete first epoch or holdout overlap for {member}")
                unique[key]=dict(seed=seed,steps=plan.total,steps_per_epoch=plan.steps_per_epoch,
                    training_feeds=len(plan.feeds),holdout_feeds=len(plan.holdout),
                    holdout_sha256=plan_sha([plan.holdout]),plan_sha256=plan_sha(plan.plan))
                del plan,first_epoch
            result[member]=unique[key]
    return result


class RankerSnapshots:
    def __init__(self,output,identity,previous=None,*,stop_after=None,deadline=None):
        self.output=output
        self.identity=identity
        self.previous=previous
        self.stop_after=stop_after
        self.deadline=deadline
        self.stop_requested=False
        self.start=0
        self.last=time.monotonic()

    def restore(self,run,initial):
        self.plan=plan_sha(run.plan.plan)
        if "plan_sha256" in self.identity and (self.plan!=self.identity["plan_sha256"] or
                run.plan.total!=self.identity["steps"]):
            raise ValueError("The full official ranker batch schedule changed")
        if self.previous is None:
            return (0,*initial,0.)
        proof=json.loads(self.previous.read_text())
        file=self.previous.with_name("ranker-resume.pt")
        if (proof["identity"]!=self.identity or proof["plan_sha256"]!=self.plan or proof["total"]!=run.plan.total
                or not 0<proof["step"]<run.plan.total or digest(file)!=proof["sha256"]):
            raise ValueError("Different ranker, optimizer schedule or predecessor checkpoint")
        state=torch.load(file,map_location="cpu",weights_only=True)
        self.start=state["step"]
        if self.start!=proof["step"] or state["identity"]!=self.identity or state["plan_sha256"]!=self.plan:
            raise ValueError("Different retained ranker step")
        run.model.load_state_dict(state["model"])
        for opt,saved in zip(run.optimizers,state["optimizers"],strict=True):
            opt.load_state_dict(saved)
        ex=run.explorer
        exploration=state["explorer"]
        indices=exploration["feeds"].numpy()
        offsets=exploration["offsets"].numpy()
        if (not len(offsets) or offsets[0]!=0 or offsets[-1]!=len(indices) or np.any(np.diff(offsets)<=0)
                or not np.array_equal(np.sort(indices),np.sort(ex.pool))
                or not 0<=exploration["position"]<=len(offsets)-1):
            raise ValueError("Invalid saved exploration batch order")
        ex.plan=[indices[a:b] for a,b in zip(offsets[:-1],offsets[1:])]
        ex.position,ex.used=exploration["position"],exploration["used"]
        ex.rng.bit_generator.state=exploration["rng"]
        torch.set_rng_state(state["cpu_rng"])
        device=next(run.model.parameters()).device
        if (device.type=="cuda")!=(state["cuda_rng"] is not None):
            raise ValueError("Cannot change the device kind of a ranker checkpoint")
        if device.type=="cuda":
            torch.cuda.set_rng_state(state["cuda_rng"],device)
        return (self.start,state["best_score"],state["best_state"],state["kept_step"],
                state["loss_sum"],state["loss_n"],state["elapsed"])

    def after_step(self,run,step,best_score,best_state,kept_step,loss_sum,loss_n,started):
        if step==run.plan.total:
            return
        now=time.monotonic()
        stop=(self.stop_requested or (self.stop_after is not None and step-self.start>=self.stop_after)
              or (self.deadline is not None and now>=self.deadline))
        if not stop and step!=self.start+1 and now-self.last<900:
            return
        ex=run.explorer
        offsets=np.r_[0,np.cumsum([len(batch) for batch in ex.plan],dtype=np.int64)]
        ids=np.concatenate(ex.plan) if ex.plan else np.empty(0,np.int64)
        device=next(run.model.parameters()).device
        state=dict(identity=self.identity,step=step,plan_sha256=self.plan,model=run.model.state_dict(),
                   optimizers=[opt.state_dict() for opt in run.optimizers],best_score=best_score,
                   best_state=best_state,kept_step=kept_step,loss_sum=loss_sum,loss_n=loss_n,
                   elapsed=time.time()-started,cpu_rng=torch.get_rng_state(),
                   cuda_rng=torch.cuda.get_rng_state(device) if device.type=="cuda" else None,
                   explorer=dict(feeds=torch.from_numpy(ids),offsets=torch.from_numpy(offsets),used=ex.used,
                                 position=ex.position,rng=ex.rng.bit_generator.state))
        self.output.mkdir(parents=True,exist_ok=True)
        file=self.output/"ranker-resume.pt"
        tmp=file.with_suffix(".pending")
        torch.save(state,tmp)
        sha=digest(tmp)
        tmp.replace(file)
        marker=self.output/"fdx-ranker-progress.json"
        pending=marker.with_suffix(".pending")
        pending.write_text(json.dumps(dict(identity=self.identity,restored_step=self.start,step=step,
            total=run.plan.total,plan_sha256=self.plan,sha256=sha),indent=2)+"\n")
        pending.replace(marker)
        self.last=now
        print(f"Saved {self.identity['member']} at native ranker step {step}/{run.plan.total}",flush=True)
        if stop:
            raise EndSegment


def native_loop(snapshots):
    """Insert resume hooks around the pinned loop. The loss, updates and model selection run upstream."""
    source_file=Path(inspect.getfile(train._run_steps))
    if digest(source_file)!=TRAINER_SHA:
        raise ValueError("The published ranker training code changed")
    source=inspect.getsource(train._run_steps)
    original="    for step, batch_feeds in enumerate(run.plan.plan):"
    final_line="    train_minutes = round((time.time() - started) / 60, 1)"
    if source.count(original)!=1 or source.count(final_line)!=1:
        raise ValueError("Cannot locate the native ranker training boundaries")
    source=source.replace(original,'''    start, best_score, best_state, kept_step, loss_sum, loss_n, elapsed = (
        snapshots.restore(run, (best_score, best_state, kept_step, loss_sum, loss_n)))
    started -= elapsed
    for step in range(start, total):
        batch_feeds = run.plan.plan[step]''')
    source=source.replace(final_line,
        "        snapshots.after_step(run,step+1,best_score,best_state,kept_step,loss_sum,loss_n,started)\n\n"+final_line)
    namespace={**vars(train),"snapshots":snapshots}
    exec(compile(source,str(source_file),"exec"),namespace)
    return namespace["_run_steps"]
