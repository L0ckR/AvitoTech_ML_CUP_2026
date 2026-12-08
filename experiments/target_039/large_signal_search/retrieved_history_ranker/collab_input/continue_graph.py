"""Continue the real-input ranker with its exact optimizer state; train and evaluate by milestone."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import numpy as np
import torch

from . import pair
from .adapter import CollabInput, expand_model
from .. import adapt, evaluate as ev, train
from ..domain import exploration
from ..muon import make_optimizers

PAIRED_SHA = "9032fff273824ef9c2b0d708f105bf8b7b86c50f40e83e0d3697c49b47afc25f"
MILESTONES = (80,128,256,512,1024,2048,3072,4096,5120)
CHECKPOINTS = MILESTONES


def schedule():
    return train.order(SimpleNamespace(seed=42, order_seed=42, parts=512, epochs=10))


def save(path, state):
    with NamedTemporaryFile(dir=path.parent,delete=False) as temp:
        tmp=Path(temp.name)
    try:
        torch.save(state,tmp)
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def tag(seed):
    return f"cross-buyer-graph-muon{seed}"


def job_for(seed):
    return train.WORK/"collab_input"/tag(seed)


def configure(seed,device):
    return SimpleNamespace(seed=seed, parts=512, epochs=10, order_seed=42, device=device,
                           normalization="independent", microbatch=128)


class GraphRun:
    def __init__(self, seed, device, folder=None):
        self.seed = seed
        self.folder = job_for(seed) if folder is None else folder
        self.folder.mkdir(parents=True,exist_ok=True)
        self.args = configure(seed,device)
        self.plan = schedule()
        if seed == 42:
            path = pair.WORK/"paired.pt"
            origin = ev.sha(path)
            report = json.loads((pair.HERE/"paired-results.json").read_text())
            if origin != PAIRED_SHA or origin != report["checkpoint_sha"]:
                raise ValueError("Different real-vs-zero origin")
            anchor = torch.load(path,map_location="cpu",weights_only=True)
            base = expand_model(train.new_model())
            base.load_state_dict(anchor["models"]["real"],strict=True)
            self.origin_index, self.origin_steps = pair.STOP, anchor["records"][-1]["steps"]
            if (self.origin_steps!=3875 or anchor["records"]!=report["training"]
                    or anchor["recipe"]["parts"]!=self.plan[pair.START:pair.STOP].tolist()):
                raise ValueError("Real arm has another training schedule")
            optimizer_state = anchor["opts"]["real"]
        elif seed == 666:
            path = train.WORK/"full-retrieval-muon666"/"64.pt"
            origin = ev.sha(path)
            anchor = torch.load(path,map_location="cpu",weights_only=True)
            c = anchor["config"]
            if (anchor["index"]!=64 or c["seed"]!=666 or c["parts"]!=512 or c["epochs"]!=10
                    or c["microbatch"]!=128 or c["objective"]!="click+order/independent"
                    or not np.array_equal(c["plan"],self.plan)):
                raise ValueError("Seed 666 requires the matching source checkpoint at 64")
            native=train.new_model()
            native.load_state_dict(anchor["model"],strict=True)
            base=expand_model(native)
            self.origin_index, self.origin_steps = 64, pair.SOURCE_STEPS
            optimizer_state=None
        else:
            raise ValueError("Expected seed 42 or 666")
        self.recipe = dict(seed=seed,origin_sha=origin,origin_index=self.origin_index,origin_steps=self.origin_steps,
                           model_config=base.config.to_dict(), order_seed=42, total_shards=len(self.plan),
                           normalization="independent", microbatch=128)
        self.model = base.to(device)
        self.opts = make_optimizers(self.model)
        if optimizer_state is not None:
            for opt,state in zip(self.opts,optimizer_state,strict=True):
                opt.load_state_dict(state)
        self.steps, self.index, self.records = self.origin_steps, self.origin_index, []
        resume=self.folder/"resume.pt"
        if resume.exists():
            state=torch.load(resume,map_location="cpu",weights_only=True)
            self._restore(state)

    def _restore(self,state):
        if state["recipe"]!=self.recipe or state["index"]!=self.origin_index+len(state["records"]):
            raise ValueError("Incompatible graph continuation checkpoint")
        steps=self.origin_steps
        for j,row in enumerate(state["records"],self.origin_index):
            steps+=(row["visits"]+train.EFFECTIVE_BATCH-1)//train.EFFECTIVE_BATCH
            if row["index"]!=j+1 or row["part"]!=self.plan[j] or row["steps"]!=steps:
                raise ValueError("Unexpected update in saved trajectory")
        if state["steps"]!=steps:
            raise ValueError("Inconsistent optimizer step count")
        self.model.load_state_dict(state["model"],strict=True)
        for opt,saved in zip(self.opts,state["opts"],strict=True):
            opt.load_state_dict(saved)
        self.index,self.steps,self.records=state["index"],steps,state["records"]

    def learn(self, shard, block, lut, graph, probability, eligible, *, position_factors=None, gradient_norms=None):
        j=self.index
        if shard.part!=self.plan[j] or shard.split!="train":
            raise ValueError("Off-schedule source shard")
        bound=pair.BoundRanker(self.model,graph,False)
        self.steps,n,loss=train.learn_shard(bound,self.opts,self.steps,j,len(self.plan),
                                            shard,block,lut,probability,eligible,self.args,
                                            position_factors=position_factors, gradient_norms=gradient_norms)
        self.index+=1
        row=dict(index=self.index,part=int(shard.part),steps=self.steps,visits=n,
                 candidates=int(shard.size[eligible].sum()),loss=loss)
        self.records.append(row)
        return row

    def persist(self):
        state=dict(recipe=self.recipe,index=self.index,steps=self.steps,model=self.model.state_dict(),
                   opts=[o.state_dict() for o in self.opts],records=self.records)
        if self.index in CHECKPOINTS:
            save(self.folder/f"{self.index}.pt",{k:v for k,v in state.items() if k!="opts"})
        save(self.folder/"resume.pt",state)
        ev.write_report(self.folder/"progress.json",dict(index=self.index,steps=self.steps,
                                                       seed=self.seed,last=self.records[-1]))


def load_source_graph(seed,step,device="cpu"):
    if step not in CHECKPOINTS or seed not in (42,666):
        raise ValueError("Unknown graph checkpoint")
    if (seed,step)==(42,80):
        path=pair.WORK/"paired.pt"
        if ev.sha(path)!=PAIRED_SHA:
            raise ValueError("Unrecognized seed-42 graph origin")
        state=torch.load(path,map_location="cpu",weights_only=True)
        if state["records"][-1]["index"]!=80 or state["records"][-1]["steps"]!=3875:
            raise ValueError("Incomplete graph pair at source 80")
        model=expand_model(train.new_model())
        model.load_state_dict(state["models"]["real"],strict=True)
        return model.to(device).eval(),PAIRED_SHA
    folder=job_for(seed)
    path=folder/f"{step}.pt"
    state=torch.load(path,map_location="cpu",weights_only=True)
    if state["index"]!=step or state["recipe"]["seed"]!=seed:
        raise ValueError("Graph milestone and requested step differ")
    model=expand_model(train.new_model())
    model.load_state_dict(state["model"],strict=True)
    if model.config.to_dict()!=state["recipe"]["model_config"]:
        raise ValueError("Graph model input layout differs")
    return model.to(device).eval(),ev.sha(path)


def converter_for(shard):
    graph=None
    def convert(block,ids,lut):
        nonlocal graph
        if graph is None:
            graph=CollabInput(block)
        elif graph.block is not block:
            raise ValueError("A distinct block requires its own graph")
        return graph.convert(ids,lut)
    return convert


def predictions(seed,step,args,split,variant):
    folder=job_for(seed)
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/f"{step}-forecast.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _predictions(seed,step,args,split,variant,folder)


def _predictions(seed,step,args,split,variant,folder):
    model, source_sha=load_source_graph(seed,step,args.device)
    name=tag(seed)
    raw=train.PRED/f"{name}-{step}-{split}.parquet"
    note=folder/f"{step}-{split}-source.json"
    bank=train.get_bank(split,args.bank_mode,args.device)
    if not note.exists() or not raw.exists():
        train.predict(model,split,bank,name,step,args,converter_for=converter_for)
        ev.write_report(note,dict(source_sha=source_sha,forecast_sha=ev.sha(raw)))
    proof=json.loads(note.read_text())
    if proof!={"source_sha":source_sha,"forecast_sha":ev.sha(raw)}:
        raise ValueError("Stored source forecast differs from its receipt")
    if variant=="source":
        return raw,proof
    ft=folder/f"{step}-ft.pt"
    roster,fit_sha=adapt.fit_roster()
    if not ft.exists():
        if split!="val":
            raise ValueError("A validation-day adapter must have been trained and evaluated first")
        log=adapt.finetune(model,roster,bank,args,converter_for=converter_for)
        save(ft,dict(model=model.state_dict(),source_sha=source_sha,fit_sha=fit_sha,training=log))
    saved=torch.load(ft,map_location="cpu",weights_only=True)
    if saved["source_sha"]!=source_sha or saved["fit_sha"]!=fit_sha:
        raise ValueError("Validation-day adapter has a different source or fit roster")
    model.load_state_dict(saved["model"],strict=True)
    ft_only=name+"-ftonly"
    single=train.PRED/f"{ft_only}-{step}-{split}.parquet"
    out=train.PRED/f"{name}-ft50-{step}-{split}.parquet"
    meta=folder/f"{step}-{split}-ft50.json"
    receipt=dict(source_sha=source_sha,source_forecast_sha=proof["forecast_sha"],fit_sha=fit_sha,
                 adapted_sha=ev.sha(ft),weight=.5)
    if not out.exists() or not meta.exists() or not single.exists():
        train.predict(model,split,bank,ft_only,step,args,converter_for=converter_for)
        adapt.half_mix(raw,single,out,split)
        ev.write_report(meta,dict(**receipt,adapted_forecast_sha=ev.sha(single),forecast_sha=ev.sha(out)))
    check=dict(**receipt,adapted_forecast_sha=ev.sha(single),forecast_sha=ev.sha(out))
    if json.loads(meta.read_text())!=check:
        raise ValueError("Stored validation-day forecasts differ from their checkpoint")
    return out,check


def evaluate(seed,step,args,variant="source",release=False):
    label=f"{tag(seed)}-{step}-{variant}"
    dest=pair.HERE/f"{label}-metrics.json"
    path,proof=predictions(seed,step,args,"val",variant)
    report=ev.score_validation(path)
    report["graph_provenance"]=proof
    ev.write_report(dest,report)
    print(label,"weight",report["selected_weight"],"eligible",report["eligible"],
          [report["waves"][w]["selected_vs_parent"]["delta"] for w in ("early","late")],flush=True)
    if release and report["eligible"]:
        test, test_proof=predictions(seed,step,args,"test",variant)
        out=pair.HERE/f"submission-{label}.parquet"
        report["release"]=ev.build_test(test,out,report["selected_weight"])
        report["release"]["test_graph_provenance"]=test_proof
        ev.write_report(dest,report)


def run(args):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if args.cuda_memory_gib is not None:
        if args.device!="cuda" or args.cuda_memory_gib<=0:
            raise ValueError("A positive CUDA allocator cap requires CUDA")
        total=torch.cuda.get_device_properties(args.device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.,args.cuda_memory_gib*2**30/total))
    if len(set(args.seeds))!=len(args.seeds):
        raise ValueError("Repeated seed")
    with ExitStack() as stack:
        for seed in sorted(args.seeds):
            job=job_for(seed)
            job.mkdir(parents=True,exist_ok=True)
            lock=stack.enter_context((job/"training.lock").open("a"))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.stage!="train":
            for seed in args.seeds:
                evaluate(seed,args.step,args,args.variant,release=args.stage=="release")
            return
        members=[GraphRun(seed,args.device) for seed in args.seeds]
        for member in members:
            for step in MILESTONES:
                if step<=min(member.index,args.stop) and not (pair.HERE/f"{tag(member.seed)}-{step}-source-metrics.json").exists():
                    evaluate(member.seed,step,args)
        first=min(m.index for m in members)
        if first>=args.stop:return
        bank=train.get_bank("train",args.bank_mode,args.device)
        excluded=pair.excluded_buyers()
        for j in range(first,args.stop):
            shard,block,lut=train.prepare("train",int(members[0].plan[j]),bank,args.device)
            graph=CollabInput(block)
            p=exploration(shard)
            if p.shape!=(len(shard),) or not np.isfinite(p).all() or p.min()<0 or p.max()>1:
                raise ValueError("Invalid policy probabilities for source training")
            eligible=np.flatnonzero(~np.isin(shard.uid,excluded))
            for m in members:
                if m.index>j:continue
                row=m.learn(shard,block,lut,graph,p,eligible)
                m.persist()
                print(tag(m.seed),row,flush=True)
            del graph,block,lut,shard
            if j+1 in MILESTONES:
                for m in members:
                    if m.index==j+1:evaluate(m.seed,m.index,args)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds",type=int,choices=(42,666),nargs="+",default=[42])
    cli.add_argument("--stage",choices=("train","validate","release"),default="train")
    cli.add_argument("--stop",type=int,choices=MILESTONES,default=128)
    cli.add_argument("--step",type=int,choices=CHECKPOINTS,default=128)
    cli.add_argument("--variant",choices=("source","ft50"),default="source")
    cli.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    cli.add_argument("--bank-mode",choices=("mmap","device"),default="mmap")
    cli.add_argument("--microbatch",type=int,default=64,help="Validation, adaptation and test batch cap; source training remains at 128")
    cli.add_argument("--cuda-memory-gib",type=float)
    from ..gpu_queue import lease
    args = cli.parse_args()
    with lease(args.device):
        run(args)
