"""Estimate repeatable within-item audience differences using disjoint earlier buyers."""
import argparse
import ctypes
import hashlib
import json
import subprocess

import numpy as np
import polars as pl

from ..sequential_transducer.context_readout.fit import make_baseline
from ..supervised_item_identity.trajectory_choice.intent_filter.fit import target_fit
from ..target_guided_updates.evaluate import FIT_END,TUNE_END,assess,compare,official_scorer
from .extract import query_context
from .stage import CUT,BANK,HERE,QUERY,WORK,onefile


def compute(t,offset,u,h,cut):
    source=HERE/"separation.cpp"
    so=WORK/("separation-"+hashlib.sha256(source.read_bytes()).hexdigest()[:12]+".so")
    if not so.exists():
        subprocess.run(["g++","-std=c++17","-O3","-march=native","-shared","-fPIC","-fopenmp",str(source),"-o",str(so)],check=True)
    lib=ctypes.CDLL(str(so))
    ptr=np.ctypeslib.ndpointer
    lib.separation.argtypes=[ctypes.c_int if k=="int" else ptr(dtype=k,flags="C_CONTIGUOUS")
                        for k in "int i4 i8 i4 i4 i1 i1 i4 i4 int i1 i1 i8 i4 i1 u1 i8 i4 f4".split()]
    lib.separation.restype=None
    order=np.flatnonzero(t>=0)
    order=order[np.argsort(t[order],kind="stable")].astype("i4")
    groups,lengths=np.unique(t[order],return_counts=True)
    q=np.repeat(np.arange(len(u),dtype="i4"),np.diff(offset))
    out=np.zeros((len(t),12),"f4")
    lib.separation(len(groups),groups.astype("i4"),np.r_[0,lengths.cumsum(dtype="i8")],order,q,u,h,
                   onefile(BANK,"source-uid"),onefile(BANK,"source-timestamp"),cut,
                   onefile(WORK,"donor-vector"),onefile(WORK,"donor-state"),onefile(BANK,"demand-ptr"),
                   onefile(BANK,"demand-doc"),onefile(WORK,"event-state"),onefile(WORK,"event-valid"),
                   onefile(BANK,"shown-ptr"),onefile(BANK,"shown-doc"),out)
    assert np.allclose(out[:,2::6],out[:,5::6]) and np.isfinite(out).all()
    return out


def axes(raw):
    return dict(repro=raw[:,0::6]*raw[:,1::6].clip(0,1),simple=raw[:,0::6],
                sham=raw[:,3::6]*raw[:,4::6].clip(0,1))


def validation():
    d,b,old,prior=make_baseline()
    f,i,y,t,cal=(d[k] for k in ("f","i","y","t","prior"))
    qterms=onefile(QUERY,"query_item")
    off=onefile(QUERY,"query_off")
    np.testing.assert_array_equal(i,onefile(QUERY,"terms")[qterms])
    keys=pl.read_parquet(QUERY/"witness.parquet",columns=["feed_id"])
    np.testing.assert_array_equal(keys["feed_id"],f)
    u,h,_,_=query_context("val",f[off[:-1]])
    raw=compute(qterms,off,u,h,2**31-1)
    np.save(WORK/"separation-val.npy",raw)
    axes_=axes(raw)
    w={k:target_fit(x[old].astype("f8"),b[old].astype("f8"),y[old],f[old]) for k,x in axes_.items()}
    weights={k:z.tolist() for k,z in w.items()}
    (HERE/"separation-frozen.json").write_text(json.dumps(weights,indent=2)+"\n")
    judge=official_scorer()
    out={}
    for wave,mask in (("calibration",cal),("early",(t>FIT_END)&(t<=TUNE_END)),("late",t>TUNE_END)):
        ff,ii,yy=f[mask],i[mask],y[mask]
        def metrics(z):return assess(z,ff,ii,yy,judge)
        cur={"base":metrics(b[mask])}
        for k,x in axes_.items():
            cur[k]=metrics((b[mask].astype("f8")+x[mask]@w[k]).astype("f4"))
        cur["sham_same"]=metrics((b[mask].astype("f8")+axes_["sham"][mask]@w["repro"]).astype("f4"))
        comparison={}
        for k,ref in (("repro","base"),("simple","base"),("sham","base"),("repro","simple"),("repro","sham"),("repro","sham_same")):
            z=compare(cur[k],cur[ref],yy)
            z["ndcg"]=float(cur[k]["ndcg"].mean())
            comparison[k+"_vs_"+ref]=z
        support={}
        for mod in (0,1):
            valid=raw[mask,mod*6+2]>0
            s=raw[mask,mod*6+1][valid];p=raw[mask,mod*6+4][valid]
            support[("vector","state")[mod]]=dict(candidates=int(valid.sum()),positives=int(yy[valid].sum()),
                median_agreement=float(np.median(s)),sham_median=float(np.median(p)),
                positive_agreement_share=float((s>0).mean()),sham_positive_agreement_share=float((p>0).mean()))
        out[wave]=dict(comparisons=comparison,support=support)
    result=dict(weights=weights,selected=out["calibration"]["comparisons"]["repro_vs_base"]["delta"]>0,waves=out)
    (HERE/"separation-results.json").write_text(json.dumps(result,indent=2)+"\n")
    print({k:v["comparisons"]["repro_vs_base"]["delta"] for k,v in out.items()},flush=True)


def source():
    from ..supervised_item_identity.trajectory_choice.intent_filter.fit import ROOT as trajectory
    terms=onefile(QUERY,"terms")
    active=np.zeros(len(terms),bool)
    active[onefile(QUERY,"query_item")]=True
    out={}
    for tag in ("late-same","late-diff","late-same-near","late-diff-near"):
        z=np.load(trajectory/tag/"roster.npy")
        ids=z[:,[0,1,1,0]].ravel()
        t=np.searchsorted(terms,ids).clip(max=len(terms)-1)
        t=np.where((terms[t]==ids)&active[t],t,-1).astype("i4")
        feeds,ix=np.unique(z[:,2:4].ravel(),return_inverse=True)
        u,h,_,_=query_context("train",feeds)
        measures=compute(t,np.arange(len(ix)+1,dtype="i8")*2,u[ix],h[ix],CUT)
        flags=measures[:,2::6]>0
        cur={}
        for m,name in ((0,"vector"),(1,"state")):
            mask=flags[:,m].reshape(-1,2,2).all((1,2))
            cur[name]={"n":int(mask.sum())}
            for k,v in axes(measures).items():
                score=v[:,m].reshape(-1,2,2)[mask]
                margin=(score[:,:,0]-score[:,:,1]).sum(1)
                cur[name][k]=float(((margin>0)+.5*(margin==0)).mean()) if len(margin) else None
        out[tag]=cur
    (HERE/"separation-source.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["val","source"])
    opt=p.parse_args()
    {"val":validation,"source":source}[opt.mode]()
