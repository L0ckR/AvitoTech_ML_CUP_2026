"""Fit a source-only context readout with ListNet and a fixed protected incumbent."""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
from scipy.optimize import minimize

from ...target_guided_updates import train as cross_base
from ...target_guided_updates.consensus.evaluate import inputs
from ...target_guided_updates.evaluate import FIT_END, TUNE_END, assess, components, digest, official_scorer, per_feed_ndcg
from ..evaluate import measurements

HERE=Path(__file__).resolve().parent
WORK=Path("/tmp/avito-sequential-transducer")
CACHE=WORK/"context-readout"
ARMS=("hstu","owner_sham","hstu_noaux","softmax")
RIDGE=(10.,1.,.1)
KEYS=("feed_id","item_id")


def make_baseline():
    data, prior=inputs()
    CACHE.mkdir(parents=True,exist_ok=True)
    file=CACHE/"cross-calibrated-base.npz"
    code_hash=digest(Path(cross_base.__file__))
    if file.exists():
        with np.load(file) as cache:
            if cache["upstream"].item()==code_hash and cache["prior_hash"].item()==prior["prior_sha256"]:
                return data,cache["baseline"],cache["train_mask"],prior
    # Reuse the exact cross-fitted calibration procedure. The patched helper only
    # changes the transfer of already-built NumPy arrays; all of them stay on CPU.
    with patch.object(cross_base,"device",lambda a: np.asarray(a)):
        clean=cross_base.protected_target()
    f=data["f"]; start,size=components(f)
    assert np.array_equal(clean["st"],start) and np.array_equal(clean["size"],size)
    fit=np.zeros(len(size),bool)
    fit[clean["use"]]=True
    assert fit.sum()==5006 and sum(clean["folds"])==5006
    mask=np.repeat(fit,size)
    b=clean["base"]
    assert np.array_equal(b[~mask],data["b"][~mask]) and np.isfinite(b).all()
    assert not (data["prior"]&mask).any() and data["t"][mask].max()<data["t"][data["prior"]].min()
    tmp=CACHE/"cross-calibrated-base-writing.npz"
    np.savez(tmp,baseline=b,train_mask=mask,upstream=np.array(code_hash),prior_hash=np.array(prior["prior_sha256"]))
    os.replace(tmp,file)
    return data,b,mask,prior


def row_mapping(folder,data):
    path=folder/"keys.parquet"
    key=pl.read_parquet(path,columns=KEYS).with_row_index("source_row")
    wanted=pl.DataFrame({"feed_id":data["f"],"item_id":data["i"]})
    assert len(key)==len(wanted) and not key.select(KEYS).is_duplicated().any()
    rows=wanted.join(key,on=list(KEYS),how="left",validate="1:1",maintain_order="left")
    assert not rows["source_row"].null_count() and np.array_equal(rows["feed_id"],data["f"])
    assert np.array_equal(rows["item_id"],data["i"])
    return rows["source_row"].to_numpy(),digest(path)


def differences(x,rows):
    result=np.empty((len(rows),64),dtype="f4")
    for a in range(0,len(rows),32768):
        w=slice(a,a+32768)
        result[w]=x[rows[w]].astype("f4")
    assert np.isfinite(result).all()
    return result


def centred_training(archive,rows,ff):
    a,n=components(ff)
    x=differences(archive,rows).astype("f8")
    mean=np.add.reduceat(x,a,axis=0)/n[:,None]
    x-=np.repeat(mean,n,axis=0)
    scale=x.std(0)
    scale=np.where(scale>1e-7,scale,1.)
    x/=scale
    return x,scale


def listnet(x,base,f,y):
    st,n=components(f)
    positives=np.add.reduceat(y,st)
    assert (positives>0).all()
    weights=y.astype("f8")/np.repeat(positives,n)
    q=len(st)
    def solve(beta,lam):
        s=base+x@beta
        s-=np.repeat(np.maximum.reduceat(s,st),n)
        odds=np.exp(s)
        den=np.add.reduceat(odds,st)
        risk=(np.log(den).sum()-weights@s)/q
        dy=(odds/np.repeat(den,n)-weights)/q
        return risk+lam*.5*np.dot(beta,beta),x.T@dy+lam*beta
    options={"maxiter":200,"ftol":1e-11,"gtol":1e-7}
    coefs=[]
    b0=np.zeros(x.shape[1],"f8")
    for lam in RIDGE:
        fit=minimize(solve,b0,args=(lam,),jac=True,method="L-BFGS-B",options=options)
        assert fit.success and np.isfinite(fit.x).all(),fit.message
        coefs.append((fit.x,{"lambda":lam,"steps":fit.nit,"objective":float(fit.fun),
                            "max_gradient_abs":float(np.abs(fit.jac).max())}))
        b0=fit.x
    return coefs


def corrections(matrix,row,coefficient,scales,f):
    # Generate all three frozen predictions in one pass; center the final scores
    # within feeds before the float32 conversion to preserve pessimistic ties.
    coeff=np.column_stack(coefficient)/scales[:,None]
    v=np.empty((len(row),len(coefficient)),dtype="f8")
    for a in range(0,len(row),32768):
        m=slice(a,a+32768)
        v[m]=matrix[row[m]].astype("f8")@coeff
    assert np.isfinite(v).all()
    st,n=components(f)
    return v-np.repeat(np.add.reduceat(v,st,axis=0)/n[:,None],n,axis=0)


def fit_arm(file,row,base,f,y,fit,cal):
    a=np.load(file,mmap_mode='r')
    assert a.shape==(len(f),64) and a.dtype==np.float16
    x,scale=centred_training(a,row[fit],f[fit])
    coeff=listnet(x,base[fit].astype("f8"),f[fit],y[fit])
    del x
    signal=corrections(a,row,[b for b,_ in coeff],scale,f)
    candidates=np.column_stack((base,(base[:,None].astype("f8")+signal).astype("f4")))
    ndcg=[float(per_feed_ndcg(f[cal],y[cal],c[cal])[1].mean()) for c in candidates.T]
    choice=int(np.argmax(ndcg))
    summary={"source_sha256":digest(file),"scale":scale.tolist(),"readouts":[info for _,info in coeff],
             "calibration_ndcg":ndcg, "selected_lambda":(None,*RIDGE)[choice],
             "selected_beta_standard_units": ([0.]*64 if choice==0 else coeff[choice-1][0].tolist()),
             "zero_update_selected":choice==0}
    if choice==0: assert np.array_equal(candidates[:,choice],base)
    return candidates[:,choice].copy(),summary


def certify_export(report):
    shards,seed=report["shards"],report["seed"]
    path=HERE/f"export-val-{shards}-{seed}.json"
    receipt=json.loads(path.read_text())
    assert receipt["keys_sha256"]==report["keys_sha256"] and receipt["rows"]==1389971
    assert receipt["split"]=="val" and receipt["seed"]==seed and receipt["shards"]==shards
    for arm in ARMS:
        assert receipt["output_sha256"][arm]==report["models"][arm]["source_sha256"]
    for arm in ("hstu","softmax","hstu_noaux"):
        weight=WORK/"weights"/str(shards)/f"{arm}-{seed}-source.pt"
        assert digest(weight)==receipt["source_checkpoint_sha256"][arm]
    report["verified_export_receipt"]={
        "sha256":digest(path), "source_weights":receipt["source_checkpoint_sha256"],
        "covered_source_feeds":receipt["coverage"], "source_logit_replay_max_error":receipt["source_logits_max_error"]}
    return report


def main(shards,seed):
    d,base,fit,baseline_provenance=make_baseline()
    f,i,y,t,cal=(d[key] for key in ("f","i","y","t","prior"))
    folder=WORK/"contexts"/str(shards)
    rows,key_digest=row_mapping(folder,d)
    scores={"base":base};models={}
    for arm in ARMS:
        scores[arm],models[arm]=fit_arm(folder/f"{arm}-{seed}.npy",rows,base,f,y,fit,cal)
        print(shards,seed,arm,models[arm]["selected_lambda"],models[arm]["calibration_ndcg"],flush=True)
    out={};judge=official_scorer()
    for wave,mask in (("early",(t>FIT_END)&(t<=TUNE_END)),("late",t>TUNE_END)):
        ff,ii,yy=f[mask],i[mask],y[mask]
        _,n=components(ff)
        assert len(n)=={"early":2069,"late":4811}[wave]
        stat={"base":assess(base[mask],ff,ii,yy,judge)}
        for arm in ARMS:
            stat[arm]=(stat["base"] if models[arm]["zero_update_selected"] else assess(scores[arm][mask],ff,ii,yy,judge))
        bylen={}
        for seg,group in (("all",n>0),("5_50",n<=50),("51_119",(n>=51)&(n<120)),("120_plus",n>=120)):
            cm=np.repeat(group,n)
            bylen[seg]={"feeds":int(group.sum()),"candidates":int(cm.sum()),
                "comparisons":{a+"_vs_"+b:measurements(stat,a,b,yy,group,cm)
                               for a,b in [*((name,"base") for name in ARMS),*(("hstu",name) for name in ARMS[1:])]}}
        out[wave]=bylen
        print(shards,seed,wave,{k:r["delta"] for k,r in bylen["all"]["comparisons"].items()},flush=True)
    verdict=all(out[w]["all"]["comparisons"]["hstu_vs_"+k]["delta"]>0 for w in out for k in ("base",*ARMS[1:]))
    report=dict(shards=shards,seed=seed,source_stage="source",keys_sha256=key_digest,
                baseline_provenance=baseline_provenance,cross_calibrated_baseline_sha256=digest(CACHE/"cross-calibrated-base.npz"),
                training_candidate_rows=int(fit.sum()),models=models,waves=out,hstu_beats_base_and_three_controls_both=verdict)
    certify_export(report)
    (HERE/f"evaluation-{shards}-{seed}.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--shards",type=int,choices=(16,128,512),default=512)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--prepare-base",action="store_true")
    args=parser.parse_args()
    if args.prepare_base:
        d,b,m,pr=make_baseline()
        print("Cross-fitted baseline",len(b),int(m.sum()),pr["old_clean_fit"],flush=True)
    else:
        main(args.shards,args.seed)
