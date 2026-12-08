"""Paired native FDX optimizer controls on the identical 24,576 density-selected slates."""
import argparse
import gc
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds
from avito_ranker.data.loader import load_split, plan_batches
from avito_ranker.metrics import ndcg_per_feed
from avito_ranker.model import Ranker
from avito_ranker.model.inputs import InputView
from avito_ranker.paths import recipe_dir
from avito_ranker.training import train as native
from avito_ranker.training.predict import predict

from ..dec04_bounded_features.covis_inputs import attach, expanded
from ..dec04_ensemble.mixer import layout
from ..dec04_native.train import CAP, MAX_FEEDS, HISTORY, SIZE_EDGES, POS_EDGES, DIST_EDGES, nuisance, source_loss
from ..dec04_stack.scores import official_report
from ..dec04_terminal.teacher import normalize
from ..fdx_pilot import blend, verify
from ..fdx_pilot.large_subset import compact_subset
from ..fdx_pilot.train import compact_train, write_array
from .replay import HOST, OUT

RESULT = OUT / "decay"
SEED = 4519
EPOCHS = 5
ARMS = {"micro-wd020":(.02,1), "micro-wd005":(.005,1), "accum4-wd020":(.02,4)}
ANCHORS = {"strict":"strict-first-native", "historical":"historical-independent"}


def save_json(path, data):
    pending=path.with_suffix(".pending")
    pending.write_text(json.dumps(data,indent=2)+"\n")
    pending.replace(path)


def save_torch(path, obj):
    pending=path.with_suffix(".pending")
    torch.save(obj,pending)
    pending.replace(path)


def source_plan():
    with np.load(HOST/"dec04_shift/arms.npz") as f:
        ids = f["density"]
    assert len(ids)==len(np.unique(ids))==24576 and np.array_equal(ids,np.sort(ids))
    with np.load(HOST/"dec04_native/panel-density160.npz") as panel:
        membership=panel["roster"][panel["adapted"]]
        assert len(membership)==160000 and np.isin(ids,membership).all()
        relative=np.searchsorted(panel["roster"],ids)
        assert np.array_equal(panel["roster"][relative],ids)
        prob=panel["prob"][relative]
    meta=read_feeds("train")
    forbidden=np.r_[read_feeds("val")["user_id"].to_numpy(),read_feeds("test")["user_id"].to_numpy()]
    assert not np.isin(meta["user_id"].to_numpy()[ids],forbidden[forbidden>0]).any()
    sizes=meta["M"].to_numpy()[ids]
    rng=np.random.default_rng(SEED)
    epochs=[plan_batches(sizes,np.arange(len(ids)),CAP,MAX_FEEDS,shuffle=True,rng=rng) for _ in range(EPOCHS)]
    for batches in epochs:
        assert np.array_equal(np.sort(np.concatenate(batches)),np.arange(len(ids)))
    h=hashlib.sha256()
    for batches in epochs:
        for batch in batches:
            h.update(np.asarray([len(batch)],dtype="<i4").tobytes())
            h.update(ids[batch].astype("<i8").tobytes())
    schedule={}
    for name,(wd,accum) in ARMS.items():
        steps=sum(math.ceil(len(epoch)/accum) for epoch in epochs)
        warmup=min(350,max(1,steps//20))
        sch=native.Schedule.from_fraction(steps,.002,warmup,.23)
        lr=np.array([sch.learning_rate(k) for k in range(steps)])
        schedule[name]=dict(steps=steps,weight_decay=wd,accum=accum,warmup_steps=warmup,
                            lr_sum=float(lr.sum()),decay_only_factor=float(np.exp(np.log1p(-wd*lr).sum())))
    note=dict(source_feeds=len(ids),candidate_rows=int(sizes.sum()),seed=SEED,epochs=EPOCHS,
              initialization="same native random weights and identical source-derived dense scaling",
              source_fidx_sha256=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
              selected_from_160000=True, positive_buyer_overlap_with_val_and_test=0,
              ordered_fidx_and_microbatch_boundaries_sha256=h.hexdigest(),microbatches=[len(e) for e in epochs],
              physical_caps=dict(candidates=CAP,feeds=MAX_FEEDS),schemes=schedule)
    return meta,ids,prob,epochs,note


def check_macro_weights():
    # The macro loss equals a single loss on all its feeds even when their examination weights differ.
    ws=np.array([0.,.1,.4,.7,1.,.3,.5])
    per_click=np.array([1.2,.7,.5,2.,0.,.6,.4])
    per_order=np.array([3,.5,.4,1.3,1.0,.2,.4])
    chunks=(np.array([0]),np.array([1,2]),np.array([3,4,5]),np.array([6]))
    actual=sum(per_click[ix].sum()/MAX_FEEDS/4 + (per_order[ix]@ws[ix])/max(1e-6,ws[ix].sum())*
               ws[ix].sum()/ws.sum() for ix in chunks)
    expected=per_click.sum()/(4*MAX_FEEDS)+per_order@ws/ws.sum()
    np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-12)


def cpu_batch_check(meta,ids,prob,recipe,base,config):
    sizes=meta["M"].to_numpy()[ids]
    h=meta["H"].to_numpy()[ids]
    ix=np.flatnonzero((sizes>=8)&(sizes<=32)&(h>0)&(h<=64))[:4]
    assert len(ix)==4
    data=compact_train(meta,ids[ix],base,torch.device("cpu"),HISTORY)
    attach("train",data,base,ids[ix])
    data.set_domain_mix(prob[ix])
    idx=np.arange(len(ix))
    rates,fold=nuisance(meta,dict(roster=ids[ix],prob=prob[ix]),idx)
    p=torch.from_numpy(prob[ix])
    edges=[torch.tensor(x) for x in (SIZE_EDGES,POS_EDGES,DIST_EDGES)]
    args=(p,recipe,torch.from_numpy(rates),torch.from_numpy(fold.astype("i8")),edges)
    torch.manual_seed(SEED)
    model=Ranker(config).eval()
    b=data.gather(idx,with_positions=True)
    with torch.no_grad():
        direct=source_loss(model,b,*args)
        main,aux=source_loss(model,b,*args,return_terms=True)
        torch.testing.assert_close(direct,main+aux,atol=0,rtol=0)
        target=float(main/4+aux)
        total=0.
        masses=1-prob[ix]
        for j in idx:
            mc,mo=source_loss(model,data.gather(idx[j:j+1],with_positions=True),*args,return_terms=True)
            total+=float(mc/4 + mo*(masses[j]/masses.sum()))
    # Each physical forward uses BF16 and its batch shape changes in this real replay.
    np.testing.assert_allclose(total,target,atol=.01,rtol=0)
    return dict(feeds=len(ix),rows=int(sizes[ix].sum()),columns=data.view.n_inputs,
                original_loss=float(direct),macro_direct=target,micro_accumulated=total,
                abs_delta=abs(target-total))


def train_arms(meta,ids,prob,epochs,note,config,base,recipe):
    device=torch.device("cuda")
    data=compact_subset(meta,ids,base,device,HISTORY,scattered=True)
    attach("train",data,base,ids)
    data.set_domain_mix(prob)
    offsets,folds=nuisance(meta,dict(roster=ids,prob=prob),np.arange(len(ids)))
    off=torch.from_numpy(offsets).to(device)
    fold=torch.from_numpy(folds.astype("i8")).to(device)
    p=torch.from_numpy(prob).to(device)
    edges=[torch.tensor(x,device=device) for x in (SIZE_EDGES,POS_EDGES,DIST_EDGES)]
    torch.manual_seed(SEED)
    init=Ranker(config).to(device)
    init.set_dense_scaling(*native.dense_statistics(data,np.arange(len(ids)),config.view,n_batches=16))
    init_state={k:v.detach().cpu().clone() for k,v in init.state_dict().items()}
    note["dense_input_count"]=int(init.dense_mean.numel())
    note["first_linear_shape"]=list(init.dense_mlp[0].weight.shape)
    note["initial_parameters_sha256"]=hashlib.sha256(b"".join(v.numpy().tobytes() for v in init_state.values())).hexdigest()
    del init
    for name,(wd,accum) in ARMS.items():
        folder=RESULT/name
        folder.mkdir(exist_ok=True)
        dst=folder/"final.pt"
        if dst.is_file():
            assert torch.load(dst,map_location="cpu",weights_only=True)["id"]==note
            continue
        model=Ranker(config).to(device)
        model.load_state_dict(init_state)
        model.train()
        opts=native.build_optimizers(model,recipe.learning_rate,wd)
        plan=note["schemes"][name]
        sched=native.Schedule.from_fraction(plan["steps"],recipe.learning_rate,plan["warmup_steps"],.23)
        torch.manual_seed(SEED+1)
        first=step=0
        resume=folder/"resume.pt"
        if resume.exists():
            checkpoint=torch.load(resume,map_location="cpu",weights_only=True)
            assert checkpoint["id"]==note
            model.load_state_dict(checkpoint["model"])
            for opt,st in zip(opts,checkpoint["optimizers"],strict=True): opt.load_state_dict(st)
            first,step=checkpoint["epoch"],checkpoint["step"]
            torch.set_rng_state(checkpoint["cpu_rng"]); torch.cuda.set_rng_state(checkpoint["gpu_rng"],device)
            del checkpoint
        for ei in range(first,EPOCHS):
            batches=epochs[ei]
            for i in range(0,len(batches),accum):
                window=batches[i:i+accum]
                exposure=np.array([(1-prob[b].astype("f8")).sum() for b in window])
                denom=max(float(exposure.sum()),1.e-6)
                for opt in opts: opt.zero_grad(set_to_none=True)
                native.set_learning_rate(opts,sched.learning_rate(step))
                for j,feeds in enumerate(window):
                    batch=data.gather(feeds,with_positions=True)
                    click,position=source_loss(model,batch,p,recipe,off,fold,edges,return_terms=True)
                    order_weight=1. if accum==1 else max(exposure[j],1.e-6)/denom
                    loss=click/accum + position*order_weight
                    loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                if step%100==0 or (i+accum>=len(batches)):
                    if not torch.isfinite(norm).item(): raise ValueError(f"{name}: nonfinite gradient at {step}")
                    print(name,ei+1,step,"/",plan["steps"],"loss",loss.item(),flush=True)
                for opt in opts: opt.step()
                step+=1
            save_torch(resume,dict(id=note,model=model.state_dict(),optimizers=[opt.state_dict() for opt in opts],
                                   epoch=ei+1,step=step,cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state(device)))
        assert step==plan["steps"]
        rng_sha=hashlib.sha256(torch.cuda.get_rng_state(device).cpu().numpy().tobytes()).hexdigest()
        save_torch(dst,dict(id=note,model=model.state_dict(),config=config.to_dict(),final_dropout_rng_sha256=rng_sha))
        del opts,model
        gc.collect()
        torch.cuda.empty_cache()
    del data
    gc.collect()
    torch.cuda.empty_cache()


def forecast(config,base,note):
    rng_marks={torch.load(RESULT/name/"final.pt",map_location="cpu",weights_only=True)["final_dropout_rng_sha256"]
               for name in ARMS}
    assert len(rng_marks)==1, "The three runs consumed different CUDA random streams"
    for split in ("val","test"):
        data=load_split(split,base,"cuda",HISTORY)
        attach(split,data,base)
        for name in ARMS:
            folder=RESULT/name
            dest=folder/f"{split}.npy"
            if dest.exists():
                assert np.load(dest,mmap_mode="r").shape==(data.n_candidates,)
                continue
            ck=torch.load(folder/"final.pt",map_location="cpu",weights_only=True)
            assert ck["id"]==note
            model=Ranker(config).cuda()
            model.load_state_dict(ck["model"])
            preds=predict(model,data,max_candidates=CAP,max_feeds=MAX_FEEDS)
            assert preds.shape==(data.n_candidates,) and np.isfinite(preds).all()
            write_array(dest,preds)
            del ck,model
        del data
        gc.collect()
        torch.cuda.empty_cache()


def report(note):
    t,off,n,g=layout("val")
    f,u=t["feed_id"].to_numpy(),t["user_id"].to_numpy()
    keys=np.column_stack([f[g],np.load(blend.FLAT/"val/cand_item_id.npy")])
    lab=verify.validation_frame(SimpleNamespace(flat=blend.FLAT,raw=blend.TEMPLATE.parent),t,g,keys)
    masks={k:v for k,v in blend.wave_masks(t).items() if k in ("all","early","late")}
    y=lab["target"].to_numpy()
    pred={k:np.load(RESULT/k/"val.npy") for k in ARMS}
    per={k:ndcg_per_feed(v,y,off,n) for k,v in pred.items()}
    solo={}
    for name,v in pred.items():
        solo[name],sig=official_report(lab,v,t,g,masks)
        for key,m in masks.items(): np.testing.assert_allclose(solo[name][key],per[name][m].mean(),atol=1e-10,rtol=0)
    pairs={name:{k:blend.pair(per[name][m],per["micro-wd020"][m],u[m],f[m]) for k,m in masks.items()}
           for name in ARMS if name!="micro-wd020"}
    chosen=max(solo,key=lambda k:solo[k]["early"])
    tt,_,tn,tg=layout("test")
    tk=np.column_stack([tt["feed_id"].to_numpy()[tg],np.load(blend.FLAT/"test/cand_item_id.npy")])
    testfile=blend.serialize_submission(RESULT/"selected-solo.parquet",np.load(RESULT/chosen/"test.npy"),tk,blend.TEMPLATE)
    transfers={}
    for label,folder in ANCHORS.items():
        anchor=HOST/"dec04_ensemble"/folder
        ao=normalize(np.load(anchor/"oof-val.npy"),n)
        at=normalize(np.load(anchor/"temporal-val.npy"),n)
        early=masks["early"]
        use=early[g]
        m=n[early]
        weights=(0.,.05,.10,.20,.40,.65,1.)
        opt=None
        records={}
        for name,v in pred.items():
            z=normalize(v,n)
            curve=[float(ndcg_per_feed((1-w)*at[use]+w*z[use],y[use],np.cumsum(m)-m,m).mean()) for w in weights]
            wi=int(np.argmax(curve)); w=weights[wi]
            vtime=(1-w)*at+w*z; voof=(1-w)*ao+w*z
            stats={}
            for wave,vv,ref,mask in (("all_oof",voof,ao,masks["all"]),("late",vtime,at,masks["late"])):
                vperf=ndcg_per_feed(vv,y,off,n); baseperf=ndcg_per_feed(ref,y,off,n)
                stats[wave]=dict(ndcg=float(vperf[mask].mean()),anchor=float(baseperf[mask].mean()),
                                 paired=blend.pair(vperf[mask],baseperf[mask],u[mask],f[mask]))
            records[name]=dict(weight=w,weights=weights,early_grid=curve,**stats)
            if opt is None or curve[wi]>opt[0]: opt=(curve[wi],name,w)
        _,selected,w=opt
        transfers[label]=dict(anchor=folder,
                              anchor_sha256={f:blend.sha256(anchor/f) for f in ("oof-val.npy","temporal-val.npy","test.npy")},
                              selected=selected,weight=w,arms=records)
        if w:
            z=normalize(pred[selected],n)
            write_array(RESULT/f"{label}-oof-val.npy",(1-w)*ao+w*z)
            write_array(RESULT/f"{label}-temporal-val.npy",(1-w)*at+w*z)
            test=(1-w)*normalize(np.load(anchor/"test.npy"),tn)+w*normalize(np.load(RESULT/selected/"test.npy"),tn)
            write_array(RESULT/f"{label}-test.npy",test)
            transfers[label]["file"]=blend.serialize_submission(RESULT/f"{label}.parquet",test,tk,blend.TEMPLATE)
    rng_sha=torch.load(RESULT/chosen/"final.pt",map_location="cpu",weights_only=True)["final_dropout_rng_sha256"]
    output=dict(protocol=note,matched_final_dropout_rng_sha256=rng_sha,
                official=sig,solo=solo,paired_vs_small_default=pairs,selected_on_early=chosen,
                standalone=testfile,transfer=transfers)
    save_json(RESULT/"results.json",output)
    save_json(Path(__file__).with_name("decay-results.json"),output)
    save_json(OUT/"decay-complete.json",dict(result=str(RESULT/"results.json"),
                                              sha256=blend.sha256(RESULT/"results.json"),selected=chosen,solo=solo))
    print("verified",chosen,solo,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight",action="store_true")
    parser.add_argument("--real-batch",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    RESULT.mkdir(exist_ok=True,parents=True)
    check_macro_weights()
    meta,ids,prob,epochs,note=source_plan()
    recipe=native.TrainingRecipe.read(recipe_dir()/"student_wide.toml")
    base=InputView(tuple(c for c in recipe.model.view.columns if c.file.startswith("ctx_")))
    assert len(base.columns)==20 and len(expanded(base).columns)==28
    config=replace(recipe.model,view=expanded(base))
    if args.preflight:
        if args.real_batch:
            note["real_cpu_forward_check"]=cpu_batch_check(meta,ids,prob,recipe,base,config)
        save_json(RESULT/"preflight.json",note)
        print(json.dumps(note,indent=2)); return
    gate=HOST/"dec04_native/panel-density160/covis/exam-adapted/source.json"
    assert gate.is_file() and json.loads(gate.read_text())["source_train_feeds"]==160000
    if (OUT/"decay-complete.json").exists():
        rec=json.loads((OUT/"decay-complete.json").read_text())
        assert blend.sha256(Path(rec["result"]))==rec["sha256"]
        return
    train_arms(meta,ids,prob,epochs,note,config,base,recipe)
    forecast(config,base,note)
    report(note)


if __name__=="__main__":
    main()
