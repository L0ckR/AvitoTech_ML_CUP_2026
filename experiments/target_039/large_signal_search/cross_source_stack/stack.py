"""Fit a single listwise ranker over independently trained production predictors."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

from evaluate import write_submission
from .library import HERE,WORK,KEYS,gather
from ..sequential_transducer.context_readout.fit import make_baseline
from ..supervised_item_identity.crossed_context.evaluate import INCUMBENT,PUBLIC_DIR,TEMPLATE
from ..target_guided_updates.evaluate import FIT_END,TUNE_END,assess,compare,components,digest,official_scorer

RIDGE=(.03,.3,3.)


def transform(signals,f,base,old=None,scale=None):
    st,n=components(f)
    fixed={} if scale is None else scale.copy()
    cols={}
    for name,raw in signals.items():
        v=raw.astype("f8")
        v-=np.repeat(np.add.reduceat(v,st)/n,n)
        if old is not None:
            fixed[name]=float(np.sqrt((np.add.reduceat(v*v,st)[old[st]]/n[old[st]]).mean()))
        z=v/max(fixed[name],1e-8)
        cols[name]=np.arcsinh(z).astype("f4")
    return cols,fixed


def competitors(f,i,y,b,fixed=False):
    st,n=components(f);rank=assess(b,f,i,y)["rank"]
    pp=[];nn=[];wt=[]
    for a,l in zip(st,n):
        rr=np.arange(a,a+l,dtype="i4");p=rr[y[rr]>0];neg=rr[y[rr]==0]
        if not len(p) or not len(neg):continue
        # Each feed has equal mass, with higher weight on swaps that matter more to full NDCG.
        pi=np.repeat(p,len(neg));ni=np.tile(neg,len(p))
        w=np.abs(1/np.log2(1.+rank[pi])-1/np.log2(1.+rank[ni]))
        discount=1/np.log2(2.+np.arange(l))
        den=float(discount@(l-1-2*np.arange(l))) if fixed else w.sum()
        pp.append(pi);nn.append(ni);wt.append(w/den)
    p=np.concatenate(pp);q=np.concatenate(nn)
    weights=np.concatenate(wt)
    weights/=weights.sum()
    assert np.isclose(weights.sum(),1.)
    return p,q,weights


def estimate(x,base,p,n,mass):
    dx=(x[p]-x[n]).astype("f8");offset=base[p].astype("f8")-base[n]
    def obj(w,pen):
        v=offset+dx@w
        return mass@np.logaddexp(0,-v)+.5*pen*(w@w),dx.T@(-mass*expit(-v))+pen*w
    beta=np.zeros(dx.shape[1]);res=[]
    for pen in RIDGE:
        z=minimize(obj,beta,args=(pen,),jac=True,method="L-BFGS-B",options=dict(maxiter=240,ftol=1e-13,gtol=1e-8))
        assert z.success and np.isfinite(z.fun),z.message
        beta=z.x
        res.append(beta.copy())
    return res


def sham_order(f,i,b,cat):
    st,n=components(f)
    order=np.lexsort((i,b,f))
    frac=np.empty(len(f),"f4");frac[order]=(np.arange(len(f))-np.repeat(st,n)+.5)/np.repeat(n,n)
    band=(frac*5).astype("i4")
    rng=np.random.default_rng(812799)
    mix=np.lexsort((rng.random(len(f)),band,cat,f))
    start=np.flatnonzero(np.r_[True,(f[mix][1:]!=f[mix][:-1])|(cat[mix][1:]!=cat[mix][:-1])|(band[mix][1:]!=band[mix][:-1])])
    dest=np.roll(mix,-1);end=np.r_[start[1:],len(mix)]
    dest[end-1]=mix[start];perm=np.empty(len(f),"i4");perm[mix]=dest
    for v in (f,cat,band):assert np.array_equal(v,v[perm])
    return perm


def design(cols,base,f,core,variant,perm=None):
    names=tuple(core) if variant=="core" else tuple(cols)
    values=np.column_stack([cols[k][perm] if variant in ("placebo","conditional_placebo") and k not in core else cols[k] for k in names])
    # Conditional corrections learn when a source is useful near the head or down the list.
    st,n=components(f)
    gap=np.repeat(np.maximum.reduceat(base,st),n)-base
    factor=np.tanh((1.5-gap)/1.5).astype("f4")
    if variant in ("conditional","conditional_placebo"):
        length=np.repeat(np.tanh(np.log2(n/80)),n).astype("f4")
        return np.column_stack((values,values*factor[:,None],values*length[:,None]))
    return np.column_stack((values,values*factor[:,None]))


def evaluate(fixed=False):
    d,b,old,meta=make_baseline();f,i,y,t,cal=(d[k] for k in ("f","i","y","t","prior"))
    keys,signals,core,origin=gather("val")
    assert np.array_equal(keys["item_id"],i) and np.array_equal(keys["feed_id"],f)
    cats=np.load("/tmp/avito-supervised-item-identity/trajectory-choice/val/cat.npy",mmap_mode="r")
    assert np.array_equal(np.load("/tmp/avito-supervised-item-identity/trajectory-choice/val/item.npy",mmap_mode="r"),i)
    perm=sham_order(f,i,b,cats)
    cols,scale=transform(signals,f,b,old)
    p,n,mass=competitors(f[old],i[old],y[old],b[old],fixed)
    judge=official_scorer();periods={"calibration":cal,"early":(t>FIT_END)&(t<=TUNE_END),"late":t>TUNE_END}
    refs={k:assess(b[m],f[m],i[m],y[m],judge) for k,m in periods.items()}
    cal0=refs["calibration"]["ndcg"].mean()
    fits={};preds={"base":refs};results={};curves={}
    for branch in ("core","full","conditional","placebo","conditional_placebo"):
        x=design(cols,b,f,core,branch,perm)
        ws=estimate(x[old],b[old],p,n,mass)
        bench=[float(cal0)]+[float(assess((b[cal]+x[cal]@w).astype("f4"),f[cal],i[cal],y[cal])["ndcg"].mean()) for w in ws]
        best=int(np.argmax(bench))
        coef=np.r_[np.zeros((1,len(ws[0]))),np.stack(ws)][best]
        fits[branch]=dict(ridge=[None,*RIDGE][best],coef=coef.tolist(),calibration=bench)
        pred=(b.astype("f8")+x@coef).astype("f4")
        preds[branch]={};results[branch]={}
        for k,m in periods.items():
            cur=assess(pred[m],f[m],i[m],y[m],judge);preds[branch][k]=cur
            yy=y[m]>0;r=refs[k];z=compare(cur,r,y[m])
            z.update(ndcg=float(cur["ndcg"].mean()),top10_enter=int((yy&(r["rank"]>10)&(cur["rank"]<=10)).sum()),
                     top10_exit=int((yy&(r["rank"]<=10)&(cur["rank"]>10)).sum()))
            results[branch][k]=z
        # The intermediate choice can select zero. Report the entire external ridge curve as sensitivity.
        curves[branch]={k:[float((assess((b[m]+x[m]@w).astype("f4"),f[m],i[m],y[m])["ndcg"]-refs[k]["ndcg"]).mean()) for w in ws] for k,m in periods.items()}
        print(branch,bench,[results[branch][k]["delta"] for k in periods],flush=True)
    selected=max(("core","full","conditional"),key=lambda k:max(fits[k]["calibration"]))
    contrasts={name:{k:compare(preds["full"][k],preds[name][k],y[m]) for k,m in periods.items()}
               for name in ("core","placebo")}
    for name in ("core","conditional_placebo"):
        contrasts["conditional_vs_"+name]={k:compare(preds["conditional"][k],preds[name][k],y[m]) for k,m in periods.items()}
    result=dict(names=list(cols),core=list(core),frozen=selected,origins=origin,source_scale=scale,fit=fits,per_arm=results,
                comparators=contrasts,sensitivity=curves,baseline_hash=meta["prior_sha256"],
                base={k:float(v["ndcg"].mean()) for k,v in refs.items()},fit_feeds=len(components(f[old])[0]),
                fit_choice_pairs=len(p),sham_changed_rows=int((perm!=np.arange(len(perm))).sum()))
    result["fixed_exogenous_denominator"]=fixed
    file="fixed-pair-results.json" if fixed else "results.json"
    (HERE/file).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


def release(fixed=False):
    file="fixed-pair-results.json" if fixed else "results.json"
    res=json.loads((HERE/file).read_text())
    arm=res["frozen"]
    pub=json.loads((PUBLIC_DIR/"public-result.json").read_text())
    assert pub["local_sha256"]==digest(INCUMBENT)
    raw=pl.read_parquet(INCUMBENT).sort(KEYS)
    keys,signal,core,origins=gather("test")
    assert keys.cast(raw.select(KEYS).schema).equals(raw.select(KEYS))
    assert tuple(res["names"])==tuple(signal) and tuple(res["core"])==tuple(core)
    f,b=raw["feed_id"].to_numpy(),raw["score"].to_numpy()
    cols,_=transform(signal,f,b,scale=res["source_scale"])
    x=design(cols,b,f,core,arm);beta=np.array(res["fit"][arm]["coef"])
    v=(b.astype("f8")+x@beta).astype("f4")
    assert len(v)==2904806 and np.isfinite(v).all()
    dest=HERE/("submission-production-fixed-pair.parquet" if fixed else "submission-production-experts.parquet")
    with TemporaryDirectory(dir=HERE) as t:
        path=Path(t)/"result.parquet";write_submission(keys.with_columns(pl.Series("score",v)),TEMPLATE,path)
        check=pl.read_parquet(path);template=pl.read_parquet(TEMPLATE)
        assert check.schema==template.schema and check.select(KEYS).equals(template.select(KEYS))
        np.testing.assert_array_equal(check.sort(KEYS)["score"],v)
        path.replace(dest)
    receipt=dict(file=dest.name,sha256=digest(dest),baseline_sha256=digest(INCUMBENT),fit_sha256=digest(HERE/file),test_sources=origins,arm=arm,public=None)
    dest.with_suffix(".json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("evaluate","release"));p.add_argument("--fixed",action="store_true");args=p.parse_args()
    if args.action=="evaluate": evaluate(args.fixed)
    else:release(args.fixed)
