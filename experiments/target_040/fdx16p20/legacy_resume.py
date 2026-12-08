"""Resume the two archived teacher loops without changing their minibatches or checkpoint selection."""
import inspect
import json
from pathlib import Path
import time

import numpy as np
import torch

from .kaggle_legacy_seeds import TRAINERS,compiled
from .legacy import PlateauSaved
from .ranker_resume import EndSegment,plan_sha
from .storage import digest


class ArchivedSnapshots:
    def __init__(self,output,identity,previous=None,*,stop_after=None,deadline=None):
        self.output=output
        self.identity=identity
        self.previous=previous
        self.stop_after=stop_after
        self.deadline=deadline
        self.stop_requested=False
        self.start=0
        self.last=time.monotonic()
        self.last_file=None

    def restore(self,model,opts,batches,total,best,history,cd_loss,mix_rng,expl,pool):
        self.plan=plan_sha(batches)
        if len(batches)!=total or total!=self.identity["steps"] or self.plan!=self.identity["plan_sha256"]:
            raise ValueError("Archived run has a different position or feed schedule")
        if self.previous is None:
            return 0,best,history,0.,0,cd_loss,expl,0,0.
        marker=json.loads(self.previous.read_text())
        step=marker["step"]
        if (marker["identity"]!=self.identity or not 0<step<self.identity["target_step"] or
                marker["file"]!=f"legacy-step-{step}.pt"):
            raise ValueError("Checkpoint belongs to a different teacher or native step")
        file=self.previous.with_name(marker["file"])
        if digest(file)!=marker["sha256"]:
            raise ValueError("Incomplete archived optimizer checkpoint")
        state=torch.load(file,map_location="cpu",weights_only=True)
        if state["identity"]!=self.identity or state["step"]!=step:
            raise ValueError("Different archived snapshot identity")
        model.load_state_dict(state["model"])
        for opt,saved in zip(opts,state["optimizers"],strict=True):
            opt.load_state_dict(saved)
        mix=state["mix"]
        if (mix is None)!=(mix_rng is None):
            raise ValueError("Different cooldown recipe")
        offset=0
        if mix is not None:
            ids=mix["ids"].numpy()
            cuts=mix["offsets"].numpy()
            if (cuts[0]!=0 or cuts[-1]!=len(ids) or np.any(np.diff(cuts)<=0) or
                    not np.array_equal(np.sort(ids),np.sort(pool)) or not 0<=mix["position"]<len(cuts)):
                raise ValueError("Different cooldown exploration pool or offset")
            expl=[ids[i:j] for i,j in zip(cuts[:-1],cuts[1:])]
            offset=mix["position"]
            mix_rng.bit_generator.state=mix["rng"]
        torch.set_rng_state(state["cpu_rng"])
        device=next(model.parameters()).device
        if device.type=="cuda":
            torch.cuda.set_rng_state(state["cuda_rng"],device)
        name,values,pos,gauss,cache=state["numpy_rng"]
        np.random.set_state((name,values.numpy(),pos,gauss,cache))
        self.start=step
        return step,state["best"],state["history"],state["loss_sum"],state["loss_n"],state["cd_loss"],expl,offset,state["elapsed"]

    def after_step(self,step,model,opts,best,hist,loss_sum,loss_n,cd_loss,mix_rng,expl,expl_i,t0):
        if step==self.identity["target_step"]:
            if step<self.identity["steps"]:
                # The native trainer saved the required @step weights inside its evaluation block.
                raise PlateauSaved
            return
        now=time.monotonic()
        stop=(self.stop_requested or (self.deadline is not None and now>=self.deadline)
              or (self.stop_after is not None and step-self.start>=self.stop_after))
        if not stop and step!=self.start+1 and now-self.last<900:
            return
        mixture=None
        if mix_rng is not None:
            cuts=np.r_[0,np.cumsum([len(batch) for batch in expl],dtype=np.int64)]
            ids=np.concatenate(expl) if expl else np.empty(0,np.int64)
            mixture=dict(rng=mix_rng.bit_generator.state,ids=torch.from_numpy(ids),
                         offsets=torch.from_numpy(cuts),position=expl_i)
        name,values,pos,gauss,cache=np.random.get_state()
        device=next(model.parameters()).device
        state=dict(identity=self.identity,step=step,model=model.state_dict(),optimizers=[o.state_dict() for o in opts],
                   best=best,history=hist,loss_sum=loss_sum,loss_n=loss_n,cd_loss=cd_loss,mix=mixture,
                   cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device) if device.type=="cuda" else None,
                   numpy_rng=(name,torch.from_numpy(values.copy()),pos,gauss,cache),elapsed=time.time()-t0)
        self.output.mkdir(parents=True,exist_ok=True)
        file=self.output/f"legacy-step-{step}.pt"
        tmp=file.with_suffix(".pending")
        torch.save(state,tmp)
        sha=digest(tmp)
        tmp.replace(file)
        marker=self.output/"fdx-legacy-progress.json"
        pending=marker.with_suffix(".pending")
        pending.write_text(json.dumps(dict(identity=self.identity,restored_step=self.start,step=step,
                                           file=file.name,sha256=sha),indent=2)+"\n")
        pending.replace(marker)
        if self.last_file is not None and self.last_file!=file:
            self.last_file.unlink()
        self.last_file=file
        self.last=now
        print(f"Saved {self.identity['member']} at archived step {step}/{self.identity['target_step']}",flush=True)
        if stop:
            raise EndSegment


def continued_main(module,snapshots,*,source=None,**updates):
    if digest(Path(module.__file__)) not in TRAINERS.values():
        raise ValueError("Unexpected archived training implementation")
    body=inspect.getsource(module.main) if source is None else source
    loop="    for step, fb in enumerate(all_batches):"
    close="    train_min = (time.time() - t0) / 60"
    if body.count(loop)!=1 or body.count(close)!=1:
        raise ValueError("Cannot identify the native training loop")
    body=body.replace(loop,'''    if (getattr(a,"drop_cd",-1)>=0 or getattr(a,"hcap","") or
            getattr(a,"rec_q",0)>0 or getattr(a,"rho_file","") or a.time_limit):
        raise ValueError("Unsupported archived continuation settings")
    start,best,hist,run_loss,run_n,cd_loss,expl,expl_i,elapsed=snapshots.restore(
        model,opts,all_batches,total,best,hist,cd_loss,mix_rng,expl,pool)
    t0-=elapsed
    for step in range(start,total):
        fb=all_batches[step]''')
    body=body.replace(close,"        snapshots.after_step(step+1,model,opts,best,hist,run_loss,run_n,cd_loss,mix_rng,expl,expl_i,t0)\n"+close)
    return compiled(module,body,snapshots=snapshots,**updates)
