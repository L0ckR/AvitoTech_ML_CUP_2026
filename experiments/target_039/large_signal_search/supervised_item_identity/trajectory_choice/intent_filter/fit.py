"""Learn and test a candidate-competition filter on opposing buyers and on protected target slates."""
import argparse
import ctypes
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from ...crossed_context.run import accuracy, fit as fit_pair
from ....sequential_transducer.context_readout.fit import make_baseline
from ....target_guided_updates.evaluate import FIT_END, TUNE_END, assess, compare, components, digest, official_scorer

HERE = Path(__file__).resolve().parent
ROOT = Path("/tmp/avito-supervised-item-identity/trajectory-choice")
WORK = ROOT / "intent-filter"
SOURCE = ("early-same", "early-diff", "late-same", "late-diff", "late-same-near","late-diff-near")
ARMS = ("real", "shuffled", "bag", "order_only")


def library():
    WORK.mkdir(parents=True, exist_ok=True)
    src = HERE / "filter.cpp"
    output = WORK / ("filter-" + digest(src)[:12] + ".so")
    if not output.exists():
        tmp = output.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(["g++", "-O3", "-fopenmp", "-std=c++17", "-shared", "-fPIC", str(src), "-o", str(tmp)], check=True)
        os.replace(tmp, output)
    fn = ctypes.CDLL(str(output)).slate_filter
    a = np.ctypeslib.ndpointer
    fn.argtypes = [ctypes.c_int] + [a(dtype=t, flags="C_CONTIGUOUS") for t in ("i8","i8","i4","i1","u1","f4")]
    fn.restype = None
    return fn


def archive(tag, key):
    return np.load(ROOT/tag/(key+".npy"), mmap_mode="r")


def validate_kernel():
    fn = library()
    rng = np.random.default_rng(9027)
    n, h = 19, 81
    sim = rng.integers(-70,110,size=(n,128),dtype="i1")
    sim[0,::3] = -128
    match = rng.integers(0,2,size=sim.shape,dtype="u1")
    offsets = np.array([0,n], dtype="i8")
    feed = np.array([123456789034], dtype="i8")
    def call(s, m, length):
        out = np.zeros((n,2,8),"f4")
        fn(1, offsets, feed, np.array([length],"i4"), np.ascontiguousarray(s), np.ascontiguousarray(m), out)
        return out
    pred = call(sim, match, h)
    for e in range(2):
        s = sim[:,:h].astype("f8")
        s[s==-128] = np.nan
        s = np.where(np.isnan(s),np.nanmean(s,axis=0),s)/127
        l = np.exp(5*s) * (np.where(match[:,:h]&1,3.,1.) if e else 1.)
        l /= l.mean(axis=0)
        np.testing.assert_allclose(pred[:,0,4*e],np.log(l.mean(axis=1)),atol=1e-6)
        for j, reset in enumerate((.5,.125,.03125)):
            p = np.ones(n)
            for event in l.T[::-1]:
                p = ((1-reset)*p+reset)*event
                p /= p.mean()
            np.testing.assert_allclose(pred[:,0,4*e+j+1],np.log(p),atol=1e-6)
    perm = rng.permutation(n)
    np.testing.assert_allclose(call(sim[perm],match[perm],h),pred[perm],atol=1e-6)
    np.testing.assert_array_equal(call(sim,match,0),0.)
    np.testing.assert_allclose(call(sim,match,1)[:,0], call(sim,match,1)[:,1], atol=3e-7)
    return dict(checked_candidate_permutation=True, checked_empty_and_single_event=True,
                independent_filter_forward=True)


def prepare(tag):
    assert (ROOT/tag/"dataset.json").exists(), tag
    read = lambda key: archive(tag,key)
    f, ctx = read("feed"), read("ctx")
    if tag in SOURCE:
        assert np.array_equal(f[::2],f[1::2]) and len(f)%4==0
        first = np.arange(0,len(f),2,dtype="i8")
        sizes = np.full(len(first),2,dtype="i4")
    else:
        first, sizes = components(f)
        assert np.all(f[1:]>=f[:-1])
    assert np.array_equal(ctx, np.repeat(ctx[first],sizes))
    offset = np.r_[first,len(f)].astype("i8")
    assert np.array_equal(read("feed_key")[ctx[first]],f[first])
    h = read("hlen")[ctx[first]].astype("i4")
    assert h.min()>=0 and h.max()<=128
    src = read("cos")
    m = read("match")
    assert src.shape == m.shape == (len(f),128)
    path = WORK / (tag + ".npy")
    tmp = path.with_suffix(".partial.npy")
    out = np.lib.format.open_memmap(tmp,mode="w+",dtype="f4",shape=(len(f),2,8))
    out[:] = 0.
    library()(len(h),offset,f[first].astype("i8"),h,src,m,out)
    assert np.isfinite(out).all() and np.array_equal(out[:,0,::4],out[:,1,::4])
    if (h==0).any():
        assert not np.any(out[np.repeat(h==0,sizes)])
    out.flush()
    del out
    tmp.replace(path)
    print("scored", tag, len(h),len(f),flush=True)


def axes(raw, arm):
    if arm=="real": x=raw[:,0]
    elif arm=="shuffled": x=raw[:,1]
    elif arm=="bag": x=raw[:,0,::4]
    else:
        idx=[1,2,3,5,6,7]
        x=raw[:,0][:,idx]-raw[:,1][:,idx]
    return np.array(x,dtype="f8",order="C")


def source_arrays(tag):
    raw = np.load(WORK/(tag+".npy"),mmap_mode="r")
    def difference(x):
        return (x[::4]-x[1::4])+(x[2::4]-x[3::4])
    ctx=archive(tag,"ctx")
    cv=archive(tag,"cvec")
    uv=archive(tag,"user")
    cos=np.empty(len(cv))
    for a in range(0,len(cv),16384):
        sl=slice(a,a+16384)
        u=uv[ctx[sl]].astype("f8"); v=cv[sl].astype("f8")
        denom=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
        cos[sl]=np.divide(np.einsum("ij,ij->i",u,v),denom,out=np.zeros(len(u)),where=denom>0)
    return {k:difference(axes(raw,k)) for k in ARMS}, difference(cos)


def save(name, record):
    (HERE/name).write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")


def source():
    data={tag:source_arrays(tag) for tag in SOURCE}
    tc=np.concatenate([data[t][1] for t in SOURCE[:2]])
    cosine=float(fit_pair(tc[:,None],0.,.025)[0])
    weights={}
    for arm in ARMS:
        x=np.concatenate([data[t][0][arm] for t in SOURCE[:2]])
        weights[arm]=fit_pair(x,cosine*tc,.1)
    result={}
    for tag,(x,c) in data.items():
        pred={"cosine":c,**{k:cosine*c+x[k]@weights[k] for k in ARMS}}
        result[tag] = {k:accuracy(p) for k,p in pred.items()}
        for ref in ("cosine","shuffled","bag"):
            result[tag]["real_vs_"+ref]=dict(fixed=int(((pred[ref]<0)&(pred["real"]>0)).sum()),
                                             harmed=int(((pred[ref]>0)&(pred["real"]<0)).sum()))
    np.savez(WORK/"pair-weights.npz", **weights, cosine=cosine)
    save("source.json",dict(cosine_weight=cosine,results=result,
                            roster={t:digest(ROOT/t/"dataset.json") for t in SOURCE}))
    print({t:{k:round(z[k]["accuracy"],5) for k in ("cosine",*ARMS)} for t,z in result.items()},flush=True)


def target_fit(x,b,y,f):
    start, sz=components(f)
    x=x-np.repeat(np.add.reduceat(x,start,axis=0)/sz[:,None],sz,axis=0)
    scale=np.maximum(x.std(axis=0),.05)
    x/=scale
    def distribution(logits):
        stable=logits-np.repeat(np.maximum.reduceat(logits,start),sz)
        e=np.exp(stable)
        den=np.add.reduceat(e,start)
        return e/np.repeat(den,sz), np.log(den)
    teacher,_=distribution(b)
    empirical=y/np.repeat(np.add.reduceat(y,start),sz)
    # The incumbent distribution prevents very few impressions from reversing safe rows.
    label=.75*empirical+.25*teacher
    def obj(beta):
        v=b+x@beta
        p,ld=distribution(v)
        centered=v-np.repeat(np.maximum.reduceat(v,start),sz)
        return (ld.sum()-label@centered)/len(sz)+.05*(beta@beta),x.T@(p-label)/len(sz)+.1*beta
    res=minimize(obj,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",options=dict(maxiter=200,ftol=1e-13,gtol=1e-8))
    assert res.success and np.isfinite(res.fun),res.message
    return res.x/scale


def evaluate():
    d,b,old,_=make_baseline()
    f,i,y,t,cal=(d[k] for k in ("f","i","y","t","prior"))
    assert np.array_equal(f,archive("val","feed")) and np.array_equal(i,archive("val","item"))
    raw=np.load(WORK/"val.npy",mmap_mode="r")
    judge=official_scorer()
    masks={"calibration":cal,"early":(t>FIT_END)&(t<=TUNE_END),"late":t>TUNE_END}
    masks_count={"calibration":2524,"early":2069,"late":4811}
    references={}
    for w,m in masks.items():
        references[w]=assess(b[m],f[m],i[m],y[m],judge)
        assert len(references[w]["top"])==masks_count[w]
    def score(values):
        result={}
        for w,m in masks.items():
            cur=assess(values[m],f[m],i[m],y[m],judge)
            ref=references[w]
            z=compare(cur,ref,y[m])
            p=y[m]>0
            z.update(ndcg=float(cur["ndcg"].mean()),top10_enter=int((p&(cur["rank"]<=10)&(ref["rank"]>10)).sum()),
                     top10_exit=int((p&(cur["rank"]>10)&(ref["rank"]<=10)).sum()))
            result[w]=z
        return result
    branches={}; weights={}; pair={}
    with np.load(WORK/"pair-weights.npz") as z:
        for arm in ARMS: pair[arm]=z[arm]
    for arm in ARMS:
        x=axes(raw,arm)
        w=target_fit(x[old],b[old].astype("f8"),y[old],f[old])
        weights[arm]=w.tolist()
        v=(b.astype("f8")+x@w).astype("f4")
        branches[arm]=score(v)
        # A source-only frozen margin with its scale transported on the 5,006 older feeds.
        s=x@pair[arm]
        w1=target_fit(s[old,None],b[old].astype("f8"),y[old],f[old])
        branches["source_"+arm]=score((b.astype("f8")+s*w1[0]).astype("f4"))
        weights["source_"+arm]=w1.tolist()
        print(arm,{k:round(z["delta"],7) for k,z in branches[arm].items()},flush=True)
    save("target.json",dict(weights=weights,results=branches,
                            baselines={k:float(v["ndcg"].mean()) for k,v in references.items()},
                            fitted_feeds=int(len(components(f[old])[0])),candidate_keys=digest(ROOT/"val"/"dataset.json"),
                            independent_kernel_checks=validate_kernel()))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("check","prepare","source","evaluate"))
    parser.add_argument("tags",nargs="*")
    args=parser.parse_args()
    if args.action=="check": print(validate_kernel())
    elif args.action=="prepare":
        for tag in args.tags: prepare(tag)
    elif args.action=="source": source()
    else: evaluate()
