"""Retarget slate-size counts exactly and compare residual density selection at the same counts."""
import json
from pathlib import Path
from types import SimpleNamespace
import lightgbm as lgb
import numpy as np
import polars as pl
from avito_ranker.metrics import ndcg_per_feed
from ..dec04_exposure import fit
from ..dec04_stack import scores
from ..dec04_terminal.teacher import normalize
from ..fdx_pilot import blend, verify
from .rank import STEPS, paired, train_model
from .sample import BUDGET, OUT, fp

AREA = OUT/"size-matched"
BINS = np.array([8,10,12,15,20,25,30,40,50,65,80,100,130,160,190,220,250])
NAMES = ("size", "size-density")


def sample():
    src = np.load(OUT/"density.npz")
    orig = np.load(fit.OUT/"train/roster.npz")
    select = np.load(OUT/"arms.npz")
    pool = np.union1d(orig["ids"][orig["uniform"]], select["uniform"])
    sizes = pl.read_parquet(fit.FLAT/"train/feeds.parquet",columns=["M"])["M"].to_numpy()
    source_idx = np.searchsorted(src["ids"],pool)
    np.testing.assert_array_equal(src["ids"][source_idx],pool)
    ratio = src["ratio"][source_idx]
    strata = np.digitize(sizes[pool],BINS)
    counts = np.bincount(np.digitize(sizes[select["density"]],BINS),minlength=len(BINS)+1)
    u = np.random.default_rng(433109).exponential(size=len(pool))
    cohorts = {}
    audit = dict(candidate_pool=len(pool), source="union of two draws uniformly sampled from the bounded, eligible roster",
                 boundaries=BINS.tolist(),counts=counts.tolist(),members={})
    for arm,weights in ((NAMES[0],np.ones(len(pool))),(NAMES[1],np.clip(ratio,.05,20))):
        keep = []
        for j,count in enumerate(counts):
            if count == 0: continue
            where = np.flatnonzero(strata==j)
            assert len(where)>=count
            idx = np.argpartition((u/weights)[where],count-1)[:count]
            keep.append(where[idx])
        sel = np.sort(np.concatenate(keep))
        ids = pool[sel]
        assert len(ids)==len(np.unique(ids))==BUDGET
        np.testing.assert_array_equal(np.bincount(strata[sel],minlength=len(counts)),counts)
        cohorts[arm] = ids
        audit["members"][arm]=dict(sha256=fp(ids),mean_size=float(sizes[ids].mean()),avg_density=float(ratio[sel].mean()),
                                   avg_prandom=float(src["prandom"][source_idx[sel]].mean()))
    np.savez(AREA/"arms.npz",**cohorts)
    (AREA/"sample.json").write_text(json.dumps(audit,indent=2)+"\n")
    print("size match",audit,flush=True)


def fit_models():
    cohorts,src = np.load(AREA/"arms.npz"),np.load(OUT/"density.npz")
    info = json.loads((OUT/"train/info.json").read_text())
    for arm in NAMES:
        if (AREA/f"{arm}-fit.json").exists():continue
        ids = cohorts[arm]
        xs,ns,ys,ps,qs = [],[],[],[],[]
        for folder in (OUT/"train",fit.OUT/"train"):
            assert info["features"]==json.loads((folder/"info.json").read_text())["features"]
            with np.load(folder/"roster.npz") as roster:
                selected = np.intersect1d(ids,roster["ids"])
                loc = np.searchsorted(roster["ids"],selected)
                mask = np.isin(np.arange(len(roster["ids"])),loc)
                sizes = np.diff(roster["starts"])
                keep = np.repeat(mask,sizes)
                prob = src["prandom"][np.searchsorted(src["ids"],selected)]
                xs.append(fit.prepare_x(np.load(folder/"x.npy",mmap_mode="r"),info,keep))
                ns.append(sizes[loc]);ys.append(roster["labels"][keep]);ps.append(prob);qs.append(roster["positions"][keep])
                ids = np.setdiff1d(ids,selected)
        assert not len(ids)
        features = np.concatenate(xs)
        del xs
        n,y,p,q = map(np.concatenate,(ns,ys,ps,qs))
        train_model(arm,features,n,y,p,q,info,AREA)
        del features


def evaluate():
    table,r,keys=blend.load_split(blend.FLAT,"val",scores.ALIGN["val"])
    labels=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),table,r,keys)
    masks=blend.wave_masks(table)
    y=labels["target"].to_numpy()
    n=table["M"].to_numpy();e=masks["early"];keep=e[r];ne=n[e]
    vx,info,_=fit.matrix("val");vx=fit.prepare_x(vx,info)
    perf={}; vals={}; cut={}
    for arm in NAMES:
        m=lgb.Booster(model_file=str(AREA/f"{arm}.lgb"))
        curve={t:float(ndcg_per_feed(m.predict(vx[keep],num_iteration=t,num_threads=3).astype("f"),y[keep],np.cumsum(ne)-ne,ne).mean()) for t in STEPS}
        steps=max(curve,key=curve.get);cut[arm]=steps
        v=normalize(m.predict(vx,num_iteration=steps,num_threads=3).astype("f"),n)
        np.save(AREA/f"{arm}-val.npy",v);vals[arm]=v
        perf[arm]=dict(steps=steps,early_grid=curve,waves=scores.official_report(labels,v,table,r,masks)[0])
    perf["density_vs_size"]=paired(vals[NAMES[1]],vals[NAMES[0]],y,table,masks)
    perf["main_density_vs_size"]=paired(np.load(OUT/"density-val.npy"),vals[NAMES[0]],y,table,masks)
    perf["size_vs_uniform"]=paired(vals[NAMES[0]],np.load(OUT/"uniform-val.npy"),y,table,masks)
    del vx
    table,r,keys=blend.load_split(blend.FLAT,"test",scores.ALIGN["test"]);n=table["M"].to_numpy()
    tx,info,_=fit.matrix("test");tx=fit.prepare_x(tx,info)
    for arm,t in cut.items():
        m=lgb.Booster(model_file=str(AREA/f"{arm}.lgb"))
        v=normalize(m.predict(tx,num_iteration=t,num_threads=3).astype("f"),n)
        np.save(AREA/f"{arm}-test.npy",v)
        perf[arm]["submission"]=blend.serialize_submission(AREA/f"{arm}.parquet",v,keys,blend.TEMPLATE)
    summary=dict(sample=json.loads((AREA/"sample.json").read_text()),rank=perf)
    for p in (AREA/"results.json",Path(__file__).parent/"size-matched.json"):p.write_text(json.dumps(summary,indent=2)+"\n")
    print("size matching NDCG",[(k,perf[k]["waves"]) for k in NAMES],flush=True)


if __name__=="__main__":
    AREA.mkdir(exist_ok=True,parents=True)
    sample()
    fit_models()
    evaluate()
