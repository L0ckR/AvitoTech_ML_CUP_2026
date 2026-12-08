"""Adapt an existing FDX checkpoint using pre-display semantic and history features."""
import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import torch
from avito_ranker.data.flatten import rows_of_feeds
from avito_ranker.data.loader import load_split
from avito_ranker.metrics import ndcg_per_feed
from avito_ranker.model import Checkpoint
from avito_ranker.model.config import RankerConfig
from avito_ranker.features.store import load_input
from avito_ranker.training import finetune
from avito_ranker.training.predict import predict, tf32_matmul

from ..fdx_pilot.adapt import EXTRAS, temporal_split
from ..fdx_pilot.train import write_array
from ..dec04_exposure.fit import OUT as EXPOSE
from .. import validation

CACHE = Path(".cache/target040")
OUT = EXPOSE.parent / "dec04_adaptation"


def inputs(split, bounded=False):
    base_names=() if bounded else EXTRAS
    extras=[load_input(split,k) for k in base_names]
    folder=EXPOSE/split
    matrix=np.load(folder/"x.npy",mmap_mode="r")
    names=json.loads((folder/"info.json").read_text())["features"]
    keep=[k for k in names if k.endswith(("_peak","_logmeanexp")) or k in
            ("closest_age","best_minus_second","closest_in_category","newest_cos")]
    cols=[matrix[:, names.index(k)] for k in keep]
    semantic=np.load(CACHE/"dec04_signal"/f"{split}-semantic.npy",mmap_mode="r")
    if len(semantic)!=len(matrix) or not np.isfinite(semantic).all():
        raise ValueError(f"Incorrect semantic inputs for {split}")
    names=[*base_names,*keep,*[f"cluster_{i}" for i in range(semantic.shape[1])]]
    arrays=[*extras,*cols,semantic]
    if bounded:
        from ..dec04_bounded_features.native import NAMES
        from ..dec04_bounded_features.collect import OUT as bounded_out
        from ..dec04_signal.collaborative import DISK
        arrays.extend([np.load(bounded_out/f"{split}-priors.npy",mmap_mode="r"),
                       np.load(DISK/f"{split}-graph.npy",mmap_mode="r")])
        names.extend(NAMES)
    return np.column_stack(arrays).astype("f4",copy=False),names


def attach(val,test,raw,fit):
    train_rows=rows_of_feeds(val.candidate_offsets[fit],val.feed_sizes[fit])
    train=raw[0][train_rows]
    scale_log=(np.nanmin(train,axis=0)>=0)&(np.nanmax(train,axis=0)>20)
    train[:,scale_log]=np.log1p(train[:,scale_log].clip(0))
    mean=np.nanmean(train,axis=0)
    std=np.nanstd(train,axis=0)+1e-6
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("Nonfinite normalization")
    for data, x in zip((val,test),raw):
        z=x.copy()
        z[:,scale_log]=np.log1p(z[:,scale_log].clip(0))
        z-=mean
        z/=std
        np.clip(z,-6,6,out=z)
        np.nan_to_num(z,copy=False,nan=0.)
        data.finetune_extras=torch.from_numpy(z).to(data.device)


def run(name,base,epochs,native_source=False):
    torch.set_num_threads(2)
    folder=OUT/name
    folder.mkdir(exist_ok=True,parents=True)
    file=base/("source.pt" if native_source else "fdx.pt")
    state=torch.load(file,map_location="cpu",weights_only=True)
    checkpoint=Checkpoint(RankerConfig.from_dict(state["config"]),state["model"])
    h=state["record"]["history"] if native_source else state["max_history"]
    view=checkpoint.config.view
    rich=any(c.file.startswith("bounded_") for c in view.columns)
    storage_view=type(view)(tuple(c for c in view.columns if not c.file.startswith("bounded_")))
    val,test=[load_split(s,storage_view,"cuda",h) for s in ("val","test")]
    if rich:
        if any(c.file.startswith("bounded_cv_") for c in view.columns):
            from ..dec04_bounded_features.covis_inputs import attach as attach_source
        else:
            from ..dec04_bounded_features.native import attach as attach_source
        for split,data in (("val",val),("test",test)):
            attach_source(split,data,storage_view)
    (x, columns),(xt, test_columns)=[inputs(s,native_source) for s in ("val","test")]
    if columns!=test_columns: raise ValueError("Split feature names differ")
    base_val=np.load(base/("source-val.npy" if native_source else "fdx-val.npy"))
    table,early_fit,waves=temporal_split()
    folds=finetune.user_folds(val.user_ids,5)
    finetune.check_folds(val.user_ids,folds)
    splits=[("temporal",early_fit,np.flatnonzero(waves["early"]|waves["late"]))]
    splits.extend((f"fold{i}",f,h) for i,(f,h) in enumerate(folds))
    recipe=replace(finetune.load_finetune_recipe(),epochs=epochs,seeds=1,warmup_steps=15)
    pred_oof=np.zeros(val.n_candidates,"f4")
    test_oof=np.zeros(test.n_candidates,"f4")
    report={"init":str(file),"init_sha256":hashlib.file_digest(file.open("rb"),"sha256").hexdigest(),
            "upstream_train_feeds":state["record"]["source_train_feeds"] if native_source else state["run"]["feeds"],"new_train_feeds":0,"epochs":epochs,"features":columns,
            "features_source_train_feeds":{"semantic":131072,"within_request_history":0},"folds":[]}
    if native_source:
        report["features_source_train_feeds"].update(graph_and_item_priors_bounded_roster=630241)
    def metrics(p):
        by=ndcg_per_feed(p,val.targets,val.candidate_offsets,val.feed_sizes)
        return {k:float(by[m].mean()) for k,m in dict(all=np.ones(len(by),bool),**waves).items()}
    test_users=test.user_ids[test.user_ids>0]
    with tf32_matmul(True):
        for i,(label,fit,held) in enumerate(splits):
            fit=fit[~np.isin(val.user_ids[fit],test_users)]
            if np.intersect1d(val.user_ids[fit][val.user_ids[fit]>0],val.user_ids[held]).size:
                raise ValueError("Buyer crosses evaluation fold")
            attach(val,test,(x,xt),fit)
            model=finetune.train_fold_model(checkpoint,val,fit,5000+i,recipe)
            pred=predict(model,val,held,max_candidates=8192,max_feeds=128,tf32=True)
            testpred=predict(model,test,max_candidates=8192,max_feeds=128,tf32=True)
            rows=rows_of_feeds(val.candidate_offsets[held],val.feed_sizes[held])
            if not np.isfinite(pred[rows]).all() or not np.isfinite(testpred).all():
                raise ValueError("Nonfinite forecast")
            if label=="temporal":
                p=base_val.copy()
                p[rows]=pred[rows]
                write_array(folder/"temporal-val.npy",p)
                write_array(folder/"temporal-test.npy",testpred)
                report[label]=metrics(p)
                report["temporal_outside_held"]="source-only scores"
            else:
                pred_oof[rows]=pred[rows]
                test_oof+=testpred/5
            report["folds"].append(dict(name=label,train=len(fit),eval=len(held),fit_fidx_sha256=hashlib.sha256(fit.tobytes()).hexdigest()))
            (folder/"metrics.partial.json").write_text(json.dumps(report,indent=2))
            print(name,label,report.get(label,"scored"),flush=True)
            del model
    report["oof"]=metrics(pred_oof)
    report["source"]=metrics(base_val)
    write_array(folder/"oof-val.npy",pred_oof)
    write_array(folder/"oof-test.npy",test_oof)
    (folder/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    print(name,report["oof"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",default="full-warm")
    p.add_argument("--base",type=Path,default=CACHE/"fdx-pilot-all")
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--native-source",action="store_true")
    a=p.parse_args()
    run(a.name,a.base,a.epochs,a.native_source)
