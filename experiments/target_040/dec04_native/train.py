"""Train a context-only FDX ranker within the budget, with an optional logged-position offset."""
import argparse
import gc
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import torch

from avito_ranker.data.flatten import read_feeds
from avito_ranker.data.loader import load_split
from avito_ranker.metrics import ndcg_per_feed
from avito_ranker.model import Ranker
from avito_ranker.model.inputs import InputView
from avito_ranker.paths import recipe_dir
from avito_ranker.training import train as native
from avito_ranker.training.loss import listwise_loss, production_order_loss
from avito_ranker.training.predict import predict

from .. import validation
from ..fdx_pilot.large_subset import compact_subset
from ..fdx_pilot.train import write_array
from .panel import FLAT, OUT

CAP, MAX_FEEDS, HISTORY = 8192,128,256
SIZE_EDGES=[14,29,49,79,119,189,249]
POS_EDGES=[0,1,2,3,5,8,12,18,26,37,52,73,101,142,199,259]
DIST_EDGES=[0,1,2,3,5,8,16]


def nuisance(meta, panel, selected):
    ids=panel["roster"]
    n=meta["M"].to_numpy()[ids].astype("i8")
    off=meta["cand_off"].to_numpy()
    pos=np.load(FLAT/"train/cand_pos.npy",mmap_mode="r")
    y=np.load(FLAT/"train/cand_target.npy",mmap_mode="r")
    uid=meta["user_id"].to_numpy()[ids]
    fold=np.remainder(np.where(uid>0,uid,-1-meta["feed_id"].to_numpy()[ids]),2)
    nc=(len(SIZE_EDGES)+1)*(len(POS_EDGES)+1)*(len(DIST_EDGES)+1)*2
    count,click=np.zeros((2,nc)),np.zeros((2,nc))
    for start in range(0,len(selected),1024):
        sl=selected[start:start+1024]
        ii=ids[sl]; m=n[sl]; starts=np.cumsum(m)-m
        cr=np.arange(m.sum())+np.repeat(off[ii]-starts,m)
        q=pos[cr].astype('i4')
        end=np.repeat(np.maximum.reduceat(q,np.cumsum(m)-m),m)
        a=np.repeat(np.digitize(m,SIZE_EDGES,right=True),m)
        b=np.digitize(q,POS_EDGES,right=True)
        c=np.digitize(end-q,DIST_EDGES,right=True)
        cell=((a*(len(POS_EDGES)+1)+b)*(len(DIST_EDGES)+1)+c)*2+(end>=30)
        for k in range(2):
            # Weight by estimated exploration to limit confounding with retrieval order.
            w=np.repeat((fold[sl]==k)*(.01+panel["prob"][sl]**3),m)
            count[k]+=np.bincount(cell,weights=w,minlength=nc)
            click[k]+=np.bincount(cell,weights=w*y[cr],minlength=nc)
    priors=[]
    shape=(len(SIZE_EDGES)+1,len(POS_EDGES)+1,len(DIST_EDGES)+1,2)
    for k in (1,0):
        clicks,counts=click[k].reshape(shape),count[k].reshape(shape)
        # Pool over slate lengths for rare terminal cells.
        prior=(clicks.sum(axis=0)+.5)/(counts.sum(axis=0)+20.)
        p=(clicks+40*prior)/(counts+40.)
        priors.append(np.log(p.clip(.0003,.95)).reshape(-1))
    return np.stack(priors).astype("f4"),fold


def source_loss(model,batch,p,recipe,offset,fold,edges,soft=None,*,return_terms=False,distillation_domain=None):
    dense=model.dense_features(batch)
    with torch.autocast(batch.device.type,dtype=torch.bfloat16):
        score,order=model(batch,dense,with_position_scores=True)
    mask=batch.candidate_mask
    relevance=score
    if offset is not None:
        pos=batch.position.long()
        end=pos.masked_fill(~mask,-1).amax(1,keepdim=True)
        size=torch.bucketize(mask.sum(1),edges[0])[:,None]
        slot=torch.bucketize(pos.contiguous(),edges[1])
        dist=torch.bucketize((end-pos).clamp_min(0),edges[2])
        cell=((size*(len(POS_EDGES)+1)+slot)*(len(DIST_EDGES)+1)+dist)*2+(end>=30).long()
        nuisance=offset[fold[batch.feed_index,None],cell]
        score=score+.85*nuisance
    click=listwise_loss(score,batch.target,mask,MAX_FEEDS)
    if soft is not None:
        teacher=soft[batch.candidate_row].masked_fill(~mask,-1e4)
        distribution=torch.softmax(teacher.float(),1)*mask
        if distillation_domain is not None:
            if distillation_domain not in ("logged", "random"):
                raise ValueError("Invalid domain for the second student view")
            view = replace(batch, domain_mix=None) if distillation_domain == "random" else batch
            with torch.autocast(batch.device.type, dtype=torch.bfloat16):
                relevance = model(view, dense)
        click=.5*click+.5*listwise_loss(relevance,distribution,mask,MAX_FEEDS)
    order_loss=production_order_loss(order,batch.position,mask,1-p[batch.feed_index],recipe.position_temperature,.35)
    if return_terms:
        return click,order_loss
    return click+order_loss


def experiment(name,data,meta,panel,view,config,recipe,epochs,device,seed,output,storage_view,soft=None,teacher_record=None,schedule_epochs=None,model_factory=None,evaluation_features=None,expected_source_feeds=None,distillation_domain=None):
    folder=output/name
    folder.mkdir(exist_ok=True,parents=True)
    use_offset=name.startswith("exam")
    selected=panel["uniform" if name.endswith("uniform") else "adapted"]
    assert np.unique(selected).size==len(selected) and panel["policy_fit_roster"]==630241
    expected = expected_source_feeds if expected_source_feeds is not None else (160000 if soft is None else None)
    if expected is not None and len(selected) != expected:raise ValueError("Unexpected comparison arm size")
    epochs=int(epochs)
    p=torch.from_numpy(panel["prob"]).to(device)
    data.set_domain_mix(panel["prob"])
    table,fold=nuisance(meta,panel,selected) if use_offset else (None,None)
    offset=None if table is None else torch.from_numpy(table).to(device)
    masks=None if fold is None else torch.from_numpy(fold.astype("i8")).to(device)
    edges=[torch.tensor(e,device=device) for e in (SIZE_EDGES,POS_EDGES,DIST_EDGES)]
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=(Ranker(config) if model_factory is None else model_factory()).to(device)
    model.set_dense_scaling(*native.dense_statistics(data,selected,view,n_batches=16))
    opts=native.build_optimizers(model,recipe.learning_rate,recipe.weight_decay)
    per_epoch=len(data.plan_batches(selected,CAP,MAX_FEEDS))
    steps=per_epoch*epochs
    schedule_steps=per_epoch*(epochs if schedule_epochs is None else schedule_epochs)
    if schedule_steps<steps:raise ValueError("Learning-rate schedule shorter than training")
    schedule=native.Schedule.from_fraction(schedule_steps,recipe.learning_rate,min(350,max(1,schedule_steps//20)),.23)
    step=0
    record=dict(arm=name,source_train_feeds=len(selected),policy_fit_roster=panel["policy_fit_roster"],
                candidate_rows=int(data.feed_sizes[selected].sum()),source_seed=seed,epochs=epochs,
                selected_fidx_sha256=hashlib.sha256(panel["roster"][selected].astype("<i8").tobytes()).hexdigest(),
                columns=[c.file for c in view.columns],width=config.d_model,history=HISTORY,
                offset="crossfit train labels, slot and distance to last visible row" if use_offset else None)
    if teacher_record is not None:record["teachers"]=teacher_record
    if distillation_domain is not None:record["distillation_domain"]=distillation_domain
    if schedule_epochs is not None:record["schedule_epochs"]=schedule_epochs
    finished=folder/"source.pt"
    partial=folder/"epoch-state.pt"
    def save(path,obj):
        pending=path.with_suffix(".tmp")
        torch.save(obj,pending)
        pending.replace(path)
    if finished.exists():
        state=torch.load(finished,map_location="cpu",weights_only=True)
        if state["record"]!=record: raise ValueError(f"Incompatible weights for {name}")
        model.load_state_dict(state["model"])
    else:
        first_epoch=0
        if partial.exists():
            state=torch.load(partial,map_location="cpu",weights_only=True)
            if state["record"]!=record: raise ValueError(f"Incompatible partial run for {name}")
            model.load_state_dict(state["model"])
            for opt,values in zip(opts,state["optimizers"],strict=True): opt.load_state_dict(values)
            first_epoch,step=state["epoch"],state["step"]
            torch.set_rng_state(state["torch_rng"])
            torch.cuda.set_rng_state(state["cuda_rng"],device)
            rng.bit_generator.state=state["numpy_rng"]
        for epoch in range(first_epoch,epochs):
            model.train()
            for group in data.plan_batches(selected,CAP,MAX_FEEDS,shuffle=True,rng=rng):
                b=data.gather(group,with_positions=True)
                native.set_learning_rate(opts,schedule.learning_rate(step))
                loss=source_loss(model,b,p,recipe,offset,masks,edges,soft,distillation_domain=distillation_domain)
                for opt in opts: opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                for opt in opts: opt.step()
                step+=1
                if step%1000==0:
                    value=float(loss.item())
                    if not np.isfinite(value): raise ValueError("Nonfinite training loss")
                    print(name,step,steps,value,flush=True)
            completed=epoch+1
            save(folder/f"epoch-{completed}.pt",model.state_dict())
            save(partial,dict(record=record,model=model.state_dict(),optimizers=[opt.state_dict() for opt in opts],
                              epoch=completed,step=step,torch_rng=torch.get_rng_state(),
                              cuda_rng=torch.cuda.get_rng_state(device),numpy_rng=rng.bit_generator.state))
            print(name,"epoch",completed,flush=True)
        if step!=steps: raise ValueError(f"Training plan mismatch {step}/{steps}")
        save(finished,dict(model=model.state_dict(),config=config.to_dict(),record=record))
    del opts
    model.zero_grad(set_to_none=True)
    score_source(name,folder,model,config,record,device,storage_view,evaluation_features)


def score_source(name,folder,model,config,record,device,storage_view,evaluation_features=None):
    view=config.view
    epochs=record["epochs"]
    def save(path,obj):
        pending=path.with_suffix(".tmp")
        torch.save(obj,pending)
        pending.replace(path)
    variants={"source":model}
    snapshots=[folder/f"epoch-{i}.pt" for i in range(1,epochs+1)]
    snapshots=[path for path in snapshots if path.is_file()]
    if len(snapshots)>1:
        current=None
        for i,path in enumerate(snapshots[-3:]):
            state=torch.load(path,map_location="cpu",weights_only=True)
            if current is None:
                current=state
            else:
                for key,value in current.items():
                    if torch.is_floating_point(value): value.lerp_(state[key],1/(i+1))
        swa=Ranker(config).to(device)
        swa.load_state_dict(current)
        variants["swa"]=swa
        save(folder/"swa.pt",dict(model=current,config=config.to_dict(),record=record))
    out={}
    curve={}
    for s in ("val","test"):
        evaluation=load_split(s,storage_view,device,HISTORY)
        if storage_view!=view:
            if any(c.file.startswith("bounded_cv_") for c in view.columns):
                from ..dec04_bounded_features.covis_inputs import attach
            else:
                from ..dec04_bounded_features.native import attach
            attach(s,evaluation,storage_view)
        if evaluation_features is not None:
            evaluation_features(s,evaluation)
        if evaluation.view!=view:
            raise ValueError(f"{s} feature view differs from trained model {name}")
        if s=="val" and snapshots:
            ts=read_feeds(s)["timestamp"].to_numpy()
            early_ids=np.flatnonzero((ts>validation.FIT_END)&(ts<=validation.TUNE_END))
            trial=Ranker(config).to(device)
            mask=np.repeat(np.isin(np.arange(evaluation.n_feeds),early_ids),evaluation.feed_sizes)
            size=evaluation.feed_sizes[early_ids]
            target=evaluation.targets[mask]
            for path in snapshots:
                trial.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
                pred=predict(trial,evaluation,early_ids,max_candidates=CAP,max_feeds=MAX_FEEDS,tf32=True)[mask]
                curve[path.name]=float(ndcg_per_feed(pred,target,np.cumsum(size)-size,size).mean())
            chosen=max(curve,key=curve.get)
            state=torch.load(folder/chosen,map_location="cpu",weights_only=True)
            trial.load_state_dict(state)
            variants["early"]=trial
            save(folder/"early.pt",dict(model=state,config=config.to_dict(),record=record))
        for tag,member in variants.items():
            scores=predict(member,evaluation,max_candidates=CAP,max_feeds=MAX_FEEDS,tf32=True)
            assert scores.shape==(evaluation.n_candidates,) and np.isfinite(scores).all()
            write_array(folder/f"{tag}-{s}.npy",scores)
            if s=="val":
                by=ndcg_per_feed(scores,evaluation.targets,evaluation.candidate_offsets,evaluation.feed_sizes)
                ts=read_feeds(s)["timestamp"].to_numpy()
                out[tag]=dict(all=float(by.mean()),early=float(by[(ts>validation.FIT_END)&(ts<=validation.TUNE_END)].mean()),
                             late=float(by[ts>validation.TUNE_END].mean()))
        del evaluation
    (folder/"source.json").write_text(json.dumps(dict(**record,metrics=out["source"],variants=out,early_epoch_curve=curve),indent=2)+"\n")
    print(name,out,flush=True)


def main(args):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device=torch.device("cuda")
    if args.score_only:
        from avito_ranker.model.config import RankerConfig
        folder_base=OUT if args.panel=="panel-context-gaps" else OUT/args.panel
        if args.bounded_features:folder_base=folder_base/"bounded"
        if args.covis:folder_base=folder_base/"covis"
        for name in args.arms:
            folder=folder_base/name
            state=torch.load(folder/"source.pt",map_location="cpu",weights_only=True)
            record=state["record"]
            if name!=record["arm"]:raise ValueError("Source arm mismatch")
            config=RankerConfig.from_dict(state["config"])
            storage_view=InputView(tuple(c for c in config.view.columns if not c.file.startswith("bounded_")))
            model=Ranker(config).to(device)
            model.load_state_dict(state["model"])
            score_source(name,folder,model,config,record,device,storage_view)
        return
    with np.load(OUT/(args.panel+".npz")) as f: panel=dict(f)
    recipe=native.TrainingRecipe.read(recipe_dir()/"student_wide.toml")
    view=InputView(tuple(c for c in recipe.model.view.columns if c.file.startswith("ctx_")))
    assert len(view.columns)==20
    storage_view=view
    if args.covis:
        from ..dec04_bounded_features.covis_inputs import expanded
        view=expanded(storage_view)
    if args.bounded_features:
        if args.arms!=["exam-adapted"] or args.panel!="panel-context-gaps":
            raise ValueError("Bounded side inputs are prepared for the common adapted roster")
        from ..dec04_bounded_features.native import view as expand
        view=expand(storage_view)
    config=replace(recipe.model,view=view,d_model=args.width)
    meta=read_feeds("train")
    # Pack just the union of comparison arms. No unused feed contributes target values.
    selected=np.unique(np.concatenate([panel["uniform" if a.endswith("uniform") else "adapted"] for a in args.arms]))
    panel["policy_fit_roster"]=len(panel["roster"])
    for arm in ("uniform","adapted"):
        panel[arm]=np.searchsorted(selected,panel[arm]) if np.isin(panel[arm],selected).all() else None
    panel["roster"]=panel["roster"][selected]
    panel["prob"]=panel["prob"][selected]
    output=OUT if args.panel=="panel-context-gaps" else OUT/args.panel
    data=compact_subset(meta,panel["roster"],storage_view,device,HISTORY,scattered=True)
    if args.bounded_features:
        from ..dec04_bounded_features.native import attach
        attach("train",data,storage_view,panel["roster"])
        output=output/"bounded"
    if args.covis:
        from ..dec04_bounded_features.covis_inputs import attach
        attach("train",data,storage_view,panel["roster"])
        output=output/"covis"
    print(data.summary(),flush=True)
    for name in args.arms:
        experiment(name,data,meta,panel,view,config,recipe,args.epochs,device,4519,output,storage_view)
        gc.collect()
        torch.cuda.empty_cache()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arms",nargs="+",choices=("base-uniform","base-adapted","exam-adapted","exam-uniform"))
    p.add_argument("--panel",default="panel-context-gaps")
    extra=p.add_mutually_exclusive_group()
    extra.add_argument("--bounded-features",action="store_true")
    extra.add_argument("--covis",action="store_true")
    p.add_argument("--score-only",action="store_true")
    p.add_argument("--epochs",type=int,default=5)
    p.add_argument("--width",type=int,default=192)
    main(p.parse_args())
