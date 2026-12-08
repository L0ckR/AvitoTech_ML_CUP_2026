"""Calibrate complementary expert scores against the normalized gain for full NDCG."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from scipy.optimize import minimize, minimize_scalar

from evaluate import write_submission
from .stack import HERE,WORK,KEYS,gather,make_baseline,transform,sham_order
from ..supervised_item_identity.crossed_context.evaluate import INCUMBENT,TEMPLATE,PUBLIC_DIR
from ..target_guided_updates.evaluate import FIT_END,TUNE_END,assess,compare,components,digest,official_scorer

RIDGE=.1
GRID=(0.,.25,.5,1.)


def residuals(cols,f,b):
    x=np.column_stack(list(cols.values())).astype("f8")
    for a,n in zip(*components(f)):
        sl=slice(a,a+n);base=b[sl].astype("f8")
        t=base-base.mean()
        if np.ptp(t)<1.e-8:continue
        t/=max(np.std(t),1e-8)
        # Three smooth functions of the anchor remove the redundant part of all expert scores.
        design=np.column_stack((np.ones(n),t,np.tanh(t),np.maximum(t-1.,0.)))
        coef=np.linalg.lstsq(design,x[sl],rcond=1e-7)[0]
        x[sl]-=design@coef
    return x.astype("f4")


def target_mass(y,st,n):
    k=np.add.reduceat(y,st).astype("i4")
    idcg=np.r_[0.,(1/np.log2(np.arange(k.max())+2)).cumsum()]
    assert k.min()>0
    mass=k/idcg[k];mass/=mass.sum()
    labels=y*np.repeat(mass/k,n)
    return mass,labels


def fit(x,base,f,y):
    st,n=components(f);mass,labels=target_mass(y,st,n)
    per=np.repeat(mass,n)
    def loss(v):
        s=v-np.repeat(np.maximum.reduceat(v,st),n)
        odds=np.exp(s);z=np.add.reduceat(odds,st)
        return mass@np.log(z)-labels@s,per*odds/np.repeat(z,n)-labels
    tau=minimize_scalar(lambda temp:loss(temp*base)[0],bounds=(.05,8.),method="bounded",
                        options={"xatol":1e-9}).x
    def obj(w):
        val,grad=loss(tau*base+x@w)
        return val+.5*RIDGE*(w@w),x.T@grad+RIDGE*w
    res=minimize(obj,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",options=dict(maxiter=180,ftol=1e-13,gtol=1e-8))
    assert res.success and tau>0,res.message
    return res.x/tau,float(tau)


def evaluate():
    d,b,old,meta=make_baseline(); f,i,y,t,cal=(d[k] for k in ("f","i","y","t","prior"))
    keys,sig,core,traces=gather("val")
    assert np.array_equal(keys["feed_id"],f) and np.array_equal(keys["item_id"],i)
    cols,scale=transform(sig,f,b,old)
    k=len(core);raw=np.column_stack(list(cols.values()))
    res=residuals(cols,f,b)
    cats=np.load("/tmp/avito-supervised-item-identity/trajectory-choice/val/cat.npy",mmap_mode="r")
    perm=sham_order(f,i,b,cats)
    periods={"calibration":cal,"early":(t>FIT_END)&(t<=TUNE_END),"late":t>TUNE_END}
    judge=official_scorer();base={s:assess(b[m],f[m],i[m],y[m],judge) for s,m in periods.items()}
    arrays={"core":res[:,:k],"full":res,"placebo":np.column_stack((res[:,:k],res[perm,k:])),
            "unprojected":raw}
    out={};fits={};fixed={};allstats={}
    for name,x in arrays.items():
        coef,tau=fit(x[old].astype("f8"),b[old].astype("f8"),f[old],y[old])
        delta=x@coef
        val=[float(assess((b[cal].astype("f8")+w*delta[cal]).astype("f4"),f[cal],i[cal],y[cal])["ndcg"].mean()) for w in GRID]
        alpha=GRID[int(np.argmax(val))];fits[name]=dict(tau=tau,coef=coef.tolist(),ndcg=val,alpha=alpha)
        out[name]={};fixed[name]={};allstats[name]={}
        for s,m in periods.items():
            bb=b[m].astype("f8");z=delta[m];yy=y[m]
            fixed[name][s]=compare(assess((bb+z).astype("f4"),f[m],i[m],yy),base[s],yy)["delta"]
            stat=assess((bb+alpha*z).astype("f4"),f[m],i[m],yy,judge);allstats[name][s]=stat
            ref=base[s];pos=yy>0
            row=compare(stat,ref,yy)
            row.update(ndcg=float(stat["ndcg"].mean()),top10_enter=int((pos&(stat["rank"]<=10)&(ref["rank"]>10)).sum()),
                       top10_exit=int((pos&(stat["rank"]>10)&(ref["rank"]<=10)).sum()))
            out[name][s]=row
        print(name,tau,alpha,val,[out[name][s]["delta"] for s in periods],flush=True)
    # The unprojected arm checks the projection. It is not a candidate in this follow-up.
    sel=max(("core","full"),key=lambda name:max(fits[name]["ndcg"]))
    contrast={ref:{s:compare(allstats["full"][s],allstats[ref][s],y[m]) for s,m in periods.items()} for ref in ("core","placebo")}
    report=dict(order=list(cols),core=list(core),selected=sel,results=out,fixed_unit_delta=fixed,comparators=contrast,
        frozen=fits,source_scales=scale,baseline_sha256=meta["prior_sha256"],source_inputs=traces)
    (HERE/"proper-results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


def release():
    d=json.loads((HERE/"proper-results.json").read_text())
    branch=d["selected"];fit0=d["frozen"][branch]
    keys,signals,core,traces=gather("test")
    assert list(signals)==d["order"] and list(core)==d["core"] and fit0["alpha"]>0
    pub=json.loads((PUBLIC_DIR/"public-result.json").read_text())
    assert digest(INCUMBENT)==pub["local_sha256"]
    base=pl.read_parquet(INCUMBENT).sort(KEYS);assert keys.cast(base.select(KEYS).schema).equals(base.select(KEYS))
    b=base["score"].to_numpy();f=keys["feed_id"].to_numpy()
    cols,_=transform(signals,f,b,scale=d["source_scales"])
    x=residuals(cols,f,b)
    if branch=="core": x=x[:,:len(core)]
    v=(b.astype("f8")+fit0["alpha"]*(x@fit0["coef"])).astype("f4")
    out=HERE/"submission-source-gain-stack.parquet"
    with TemporaryDirectory(dir=HERE) as folder:
        path=Path(folder)/"submission.parquet";write_submission(keys.with_columns(pl.Series("score",v)),TEMPLATE,path)
        actual=pl.read_parquet(path);tmpl=pl.read_parquet(TEMPLATE)
        assert actual.schema==tmpl.schema and actual.select(KEYS).equals(tmpl.select(KEYS))
        np.testing.assert_array_equal(actual.sort(KEYS)["score"],v)
        assert len(v)==2904806 and len(components(f)[0])==28595
        path.replace(out)
    (HERE/"proper-submission.json").write_text(json.dumps(dict(file=out.name,sha256=digest(out),branch=branch,
        source_inputs=traces,fit_hash=digest(HERE/"proper-results.json"),public=None),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("evaluate","release"));a=p.parse_args()
    if a.action=="evaluate":evaluate()
    else:release()
