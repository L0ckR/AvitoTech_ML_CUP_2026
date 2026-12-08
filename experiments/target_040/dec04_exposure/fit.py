"""Fit source-only rankers with and without a training-only examination offset."""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from avito_ranker.metrics import ndcg_per_feed
from scipy.special import logit

from .. import validation

FLAT = Path(".cache/target040/reference-inputs/flat")
OUT = Path("/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec04_exposure")
EVAL_OUT = OUT
REPORT = Path(__file__).parent
ARMS = {"uniform": ("uniform", False), "uniform_corrected": ("uniform", True), "adapted": ("adapted", False),
        "corrected": ("adapted", True), "pooled": (None, True)}
POS_BINS = np.array([1, 2, 4, 6, 9, 13, 19, 27, 38, 53, 74, 102, 143, 200, 260])
SIZE_BINS = np.array([15, 30, 50, 80, 120, 180, 240])
ROUNDS = [96, 240, 450]


def matrix(split):
    folder = (EVAL_OUT if split != "train" else OUT) / split
    x = np.load(folder / "x.npy", mmap_mode="r")
    info = json.loads((folder/"info.json").read_text())
    with np.load(folder/"roster.npz") as f:
        roster = dict(f)
    return x, info, roster


def offsets(n, p, position, y):
    """Estimate click log-odds by position and slate size on random-labelled training groups."""
    groups = np.repeat(np.arange(len(n)),n)
    size_idx = np.digitize(n[groups],SIZE_BINS)
    position_idx = np.digitize(position,POS_BINS)
    cell = size_idx * (len(POS_BINS)+1) + position_idx
    ok = p[groups] >= .8
    shape = (len(SIZE_BINS)+1, len(POS_BINS)+1)
    count = np.bincount(cell[ok],minlength=np.prod(shape)).reshape(shape)
    click = np.bincount(cell[ok],weights=y[ok],minlength=np.prod(shape)).reshape(shape)
    pop = (click.sum(axis=0)+3)/(count.sum(axis=0)+100)
    prob = (click+100*pop)/(count+100)
    return logit(np.clip(prob[size_idx,position_idx], .0001,.9999)), dict(exploration_groups=int((p>=.8).sum()),click=click.tolist(),count=count.tolist())


def prepare_x(x, names, mask=None):
    info=names["features"]
    data=np.array(x if mask is None else x[mask],dtype="f4",order="C")
    missing=data[:,info.index("candidate_missing")] > .5
    for name in ("item_norm","user_dot_raw"):
        data[missing,info.index(name)]=0
    return data


def fit(arm):
    path=OUT/f"{arm}.lgb"
    x, info, r=matrix("train")
    selector, correct=ARMS[arm]
    chosen=np.ones(len(r["ids"]),bool) if selector is None else r[selector]
    sizes=np.diff(r["starts"])
    mask=np.repeat(chosen,sizes)
    n=sizes[chosen]
    y=r["labels"][mask]
    data=prepare_x(x,info,mask)
    base=None
    log={"feeds":int(chosen.sum()),"candidates":len(y),"arm":arm,"fraction_of_train":float(chosen.sum()/3151208)}
    if correct:
        base, exposure=offsets(n,r["p"][chosen],r["positions"][mask],y)
        log.update(exposure=exposure)
    ds=lgb.Dataset(data,label=y,group=n,init_score=base,feature_name=info["features"])
    params=dict(objective="lambdarank",label_gain=[0,1], lambdarank_truncation_level=80,
                num_leaves=45,min_data_in_leaf=140,learning_rate=.065,
                max_bin=95,feature_fraction=.88,lambda_l2=4,num_threads=4,force_col_wise=True,
                verbosity=-1,seed=4837,deterministic=True)
    print("fit",arm,n.size,len(data),flush=True)
    model=lgb.train(params,ds,num_boost_round=max(ROUNDS),callbacks=[lgb.log_evaluation(100)])
    model.save_model(path)
    log["gain"] = dict(zip(info["features"],model.feature_importance(importance_type="gain").tolist()))
    (OUT/f"{arm}.json").write_text(json.dumps(log)+"\n")
    print("complete",arm,flush=True)


def predict(arms):
    x, info, r=matrix("val")
    n=np.diff(r["starts"])
    ts=pl.read_parquet(FLAT/"val/feeds.parquet",columns=["timestamp"])["timestamp"].to_numpy()
    early=(ts>validation.FIT_END)&(ts<=validation.TUNE_END)
    late=ts>validation.TUNE_END
    x=prepare_x(x,info)
    perf={}
    best={}
    for arm in arms:
        model=lgb.Booster(model_file=str(OUT/f"{arm}.lgb"))
        scores={}
        for t in ROUNDS:
            pred=model.predict(x,num_iteration=t,num_threads=4).astype("f4")
            by=ndcg_per_feed(pred,r["labels"],r["starts"][:-1],n)
            scores[t]=dict(early=float(by[early].mean()),late=float(by[late].mean()),all=float(by.mean()))
        chosen=max(ROUNDS,key=lambda t:scores[t]["early"])
        best[arm]=chosen
        perf[arm]=dict(rounds=chosen,selected=scores[chosen],curve=scores)
        print(arm,perf[arm]["selected"],flush=True)
    record=REPORT/"source.json"
    previous=json.loads(record.read_text()) if record.exists() else {}
    previous.update(perf)
    record.write_text(json.dumps(previous,indent=2)+"\n")
    for split in ("val","test"):
        if split=="test":
            x,info,r=matrix(split)
            x=prepare_x(x,info)
        for arm,t in best.items():
            model=lgb.Booster(model_file=str(OUT/f"{arm}.lgb"))
            pred=model.predict(x,num_iteration=t,num_threads=4).astype("f4")
            assert np.isfinite(pred).all() and len(pred)==r["starts"][-1]
            np.save(OUT/f"{arm}-{split}.npy",pred,allow_pickle=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("fit","predict"))
    p.add_argument("arms",nargs="+",choices=ARMS)
    p.add_argument("--output",type=Path,default=OUT)
    args=p.parse_args()
    if args.output != OUT:
        OUT=args.output
        REPORT=args.output
    if args.stage=="fit":
        for name in args.arms:
            fit(name)
    else:
        predict(args.arms)
