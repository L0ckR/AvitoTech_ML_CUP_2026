"""Train the historical v9 attention model from scratch, one source shard at a time."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import numpy as np
import torch

from .data import prepare, source_model, microbatches
from .. import train, evaluate as ev
from ..collab_input import pair
from ..collab_input.continue_graph import schedule
from ..performance_audit.v9_cpu import SHA, sources
from ..train_collab import export as donor


ROOT=train.WORK/"v9-stream"
HERE=Path(__file__).resolve().parent


def atomic_pt(dest,state):
    with NamedTemporaryFile(dir=dest.parent,delete=False) as f:
        tmp=Path(f.name)
    try:
        torch.save(state,tmp)
        os.replace(tmp,dest)
    finally:
        tmp.unlink(missing_ok=True)


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view("u1")).hexdigest()


def protocol(args,excluded):
    base=[264,335]+[int(k) for k in schedule()[:512] if k not in (264,335)]
    plan=base.copy()
    for epoch in range(1,args.epochs):
        plan.extend(np.random.default_rng(args.seed+epoch).permutation(base).tolist())
    updates=0
    visits=0
    for part in base:
        sh=train.Shard("train",part)
        select=~np.isin(sh.uid,excluded)
        n=np.bincount((sh.size[select]+15)//16,minlength=20)[1:]
        capacity=np.minimum(512,32768//(16*np.arange(1,20)))
        updates+=int(((n+capacity-1)//capacity).sum())
        visits+=int(select.sum())
    recipe=dict(seed=args.seed,epochs=args.epochs,device_type=args.device,micro_slots=args.micro_slots,micro_feeds=args.micro_feeds,
                source_blobs=SHA,excluded_sha=digest(excluded),schedule_sha=digest(np.array(plan,"i4")),
                train_feeds_per_epoch=visits,updates_per_epoch=updates,normalization_first_shard_visits=512,
                donor_kernel_sha=hashlib.sha256((donor.HERE/"window.cpp").read_bytes()).hexdigest(),
                donor_fields=list(donor.FIELDS),warmup=500,padding=[16,64],max_feeds=512,candidate_budget=32768)
    return recipe,plan


def cpu_heads(model,device):
    if device!="cpu":
        return
    # In the lab file float32 heads explicitly disable CUDA AMP. Do the
    # equivalent for CPU AMP without changing module names or checkpoint keys.
    for layer in (model.head,model.wide):
        orig=layer.forward
        def run_fp32(x,call=orig):
            with torch.autocast("cpu",enabled=False):
                return call(x.float())
        layer.forward=run_fp32


def configure_cuda(device,gib):
    if gib is None:
        return
    if device!="cuda" or not np.isfinite(gib) or gib<=0:
        raise ValueError("A positive CUDA allocator budget requires a CUDA device")
    size=torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.,gib*2**30/size))


def context_depth(args):
    if getattr(args,"context_cache",None) is not None:
        return 0
    requested=getattr(args,"context_prefetch",None)
    if requested is not None:
        return requested
    continuation=(args.name=="v9-adam23-gpu" and args.device=="cuda" and
                  args.seed==23 and args.epochs==10 and args.stop in (128,512))
    return 4 if continuation else 0


def lr_at(step,total):
    if step<500:
        return .001*(step+1)/500
    return .001*(.03+.97*.5*(1+math.cos(math.pi*(step-500)/max(1,total-500))))


@torch.no_grad()
def statistics(model,ds,eligible,args):
    chosen=np.random.default_rng(0).choice(eligible,min(512,len(eligible)),replace=False)
    total=squares=None
    count=0
    for logical in ds.batches(chosen,shuffle=False):
        for physical in microbatches(ds,logical,args.micro_slots,args.micro_feeds):
            b=ds.gather(physical)
            x=model.dense(b)[b["cmask"]].double()
            a,v=x.sum(0),x.square().sum(0)
            total=a if total is None else total+a
            squares=v if squares is None else squares+v
            count+=len(x)
    mean=total/count
    model.set_norm(mean.float(),(squares/count-mean.square()).clamp_min(0).sqrt().float())
    return count


def update(model,opt,ds,ids,step,total_steps,args,lib):
    lr=lr_at(step,total_steps)
    for pg in opt.param_groups:pg["lr"]=lr
    opt.zero_grad(set_to_none=True)
    ix=torch.as_tensor(ids,dtype=torch.long,device=ds.device)
    production=ds.dom[ix,0].sum().clamp_min(1e-6)
    parts=microbatches(ds,ids,args.micro_slots,args.micro_feeds)
    main_sum=torch.zeros((),device=ds.device)
    for subset in parts:
        b=ds.gather(subset,with_pos=True)
        dense=model.dense(b)
        with torch.autocast(args.device,dtype=torch.bfloat16):
            score=model(b,dense,use_pos=True)
        mask=b["cmask"]
        main=lib.listwise_loss(score,b["y"],mask,norm="feed",denom=512)
        tgt=(-b["pos"].float()/10.).masked_fill(~mask,-1e4).softmax(1)*mask
        position=model.aux_out.masked_fill(~mask,-1e4).log_softmax(1)
        aux=(-(tgt*position).sum(1)*b["dom"][:,0]).sum()/production
        (main+.5*aux).backward()
        main_sum+=main.detach()*512
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return len(parts),float(main_sum)


def run(args):
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    configure_cuda(args.device,getattr(args,"cuda_memory_gib",None))
    lib,*_=sources(args.fetch_source)
    if args.stop<1 or args.epochs<1 or args.stop>args.epochs*512 or min(args.micro_slots,args.micro_feeds,args.threads)<1:
        raise ValueError("Invalid training horizon or memory bound")
    folder=ROOT/args.name
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"training.lock").open("a") as lock, ExitStack() as stack:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.manual_seed(args.seed)
        excluded=pair.excluded_buyers()
        recipe,plan=protocol(args,excluded)
        model=source_model().to(args.device)
        cpu_heads(model,args.device)
        groups=[{"params":[p for n,p in model.named_parameters() if (p.ndim>=2 and "emb" not in n)==decay],
                 "weight_decay":.02 if decay else 0.} for decay in (True,False)]
        opt=torch.optim.AdamW(groups,lr=.001,betas=(.9,.98))
        step=index=0
        records=[]
        resume=folder/"resume.pt"
        if resume.exists():
            state=torch.load(resume,map_location="cpu",weights_only=True)
            stored_recipe=dict(state["recipe"])
            # The initial complete smoke existed only on CPU, prior to recording device type.
            stored_recipe.setdefault("device_type","cpu")
            if stored_recipe!=recipe:
                raise ValueError("Existing run has a different training recipe")
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            step,index,records=state["step"],state["index"],state["records"]
            if index!=len(records) or sum(r["updates"] for r in records)!=step:
                raise ValueError("Invalid progress in checkpoint")
        capture_commit=None
        if args.name=="v9-adam23-gpu" and args.seed==23 and args.epochs==10 and args.device=="cuda":
            from .weight_average.collect import capture as capture_commit
            # Recover a commit if the previous trainer stopped after the atomic resume rename.
            capture_commit(folder,index)
        bank=train.vectors("train")
        static_cache=getattr(args,"context_cache",None)
        parts=((part,static_cache) for part in plan[index:args.stop])
        queue=None
        depth=context_depth(args)
        if depth and index<args.stop:
            from .prefetch import Window
            queue=stack.enter_context(Window(folder,plan,start=index,stop=args.stop,depth=depth))
            parts=queue
        for j,(part,context_root) in enumerate(parts,start=index):
            if part!=plan[j]:
                raise ValueError("Unexpected prefetched training shard")
            if not donor.path(part).is_file():
                if not args.build_missing:
                    raise FileNotFoundError(f"Missing native donor shard {part}, use --build-missing after staging donors")
                donor.stage([part],f"v9-{part:03d}")
            start=monotonic()
            if args.device=="cuda":
                torch.cuda.reset_peak_memory_stats()
            sh,ds=prepare("train",part,bank,args.device,context_root=context_root)
            eligible=np.flatnonzero(~np.isin(sh.uid,excluded))
            shape_batches=ds.batches(eligible,shuffle=True,rng=np.random.default_rng(137*args.seed+j))
            flat=np.concatenate(shape_batches)
            if not np.array_equal(np.sort(flat),eligible):
                raise ValueError("Missing/duplicated source visits")
            normal_rows=statistics(model.eval(),ds,eligible,args) if j==0 else 0
            model.train()
            torch.manual_seed(777*args.seed+j)
            training_start=monotonic()
            feeds=rows=n_micro=0
            main=0.
            for k,ids in enumerate(shape_batches):
                n,loss=update(model,opt,ds,ids,step,recipe["updates_per_epoch"]*args.epochs,args,lib)
                n_micro+=n
                main+=loss
                step+=1
                feeds+=len(ids)
                rows+=int(sh.size[ids].sum())
                if k<3 or (k+1)%5==0:
                    snapshot=dict(index=j,part=part,updates_done=k+1,updates_in_shard=len(shape_batches),
                                  step=step,feeds=feeds,candidates=rows,microbatches=n_micro,
                                  train_seconds=monotonic()-training_start,prepare_seconds=training_start-start)
                    ev.write_report(folder/"working.json",snapshot)
                    print(snapshot,flush=True)
            record=dict(index=j+1,part=part,updates=len(shape_batches),step=step,feeds=feeds,candidates=rows,
                        microbatches=n_micro,prepare_seconds=training_start-start,train_seconds=monotonic()-training_start,
                        mean_click_loss=main/feeds,normalization_rows=normal_rows,eligible_sha=digest(eligible),
                        donor_sha=ev.sha(donor.path(part)),native_keys_sha=donor.key_digest(part))
            if args.device=="cuda":
                record["gpu_peak_allocated_mib"]=torch.cuda.max_memory_allocated()/2**20
                record["gpu_peak_reserved_mib"]=torch.cuda.max_memory_reserved()/2**20
            if queue is not None:
                record["context_prefetch_wait_seconds"]=queue.last_wait_seconds
                record["context_prefetch_build_seconds"]=queue.last_record["build_seconds"]
                record["context_prefetch_reused"]=queue.last_record["reused"]
            if not np.isfinite(record["mean_click_loss"]):
                raise ValueError("Loss is not finite")
            records.append(record)
            state=dict(recipe=recipe,step=step,index=j+1,model=model.state_dict(),optimizer=opt.state_dict(),records=records)
            atomic_pt(resume,state)
            if capture_commit is not None:
                capture_commit(folder,j+1)
            if j+1 in {2,64,128,256,512,args.stop} or (j+1)%512==0:
                atomic_pt(folder/f"{j+1}.pt",{k:v for k,v in state.items() if k!="optimizer"})
            ev.write_report(folder/"progress.json",dict(recipe=recipe,step=step,index=j+1,records=records))
            print(record,flush=True)
            del ds,sh


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",default="v9-adam23")
    p.add_argument("--seed",type=int,default=23)
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--stop",type=int,default=2,help="Total source shard count including previously completed shards")
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--micro-slots",type=int,default=3072)
    p.add_argument("--micro-feeds",type=int,default=32)
    p.add_argument("--cuda-memory-gib",type=float,help="Optional ceiling on this process's PyTorch CUDA allocator")
    p.add_argument("--build-missing",action="store_true")
    cache=p.add_mutually_exclusive_group()
    cache.add_argument("--context-cache",type=Path,help="Read validated v9 context shards where available")
    cache.add_argument("--context-prefetch",type=int,choices=range(2,9),metavar="2..8",
                       help="Prepare a bounded look-ahead window with two CPU workers")
    cache.add_argument("--no-context-prefetch",action="store_const",const=0,dest="context_prefetch",
                       help="Disable the automatic window on v9-adam23-gpu continuation horizons 128 and 512")
    p.add_argument("--fetch-source",action="store_true")
    run(p.parse_args())
