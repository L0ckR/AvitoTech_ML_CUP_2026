"""Build protected history and offer summaries for whole categories, without labels."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import polars as pl
from scipy.stats import rankdata

from ...crossed_context.reference import SLATES, grab, hashfile, TRAIN_ROSTER
from ...dataset import CACHE

HERE=Path(__file__).resolve().parent
SOURCE=CACHE/"crossed-categories"
WORK=SOURCE/"group-state"
CUTOFF=1789689600
SEED=503911
WIDTH=36
TAGS=("early-all","early-near","late-all","late-near")


def library():
    src=HERE/"state.cpp";lib=WORK/f"state-{hashfile(src)[:12]}.so"
    if not lib.exists():
        subprocess.run(["g++","-O3","-march=native","-shared","-fPIC",str(src),"-o",str(lib)],check=True)
    dll=ctypes.CDLL(str(lib));dll.build.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*12;dll.build.restype=ctypes.c_int
    return dll


def project(path,rows,lib):
    arrays=[grab(path,n) for n in ("offset","cat","x","rank2","hlen","hcat","htype","hsource")]
    rows=np.ascontiguousarray(rows,dtype="i4")
    loc=np.empty(len(rows)*64,"i4");cats=np.empty(len(loc),"i1");state=np.empty((len(loc),WIDTH),"f4")
    keys=(rows,*arrays,loc,cats,state)
    n=lib.build(len(rows),*[v.ctypes.data for v in keys])
    assert n>=0,(path,n)
    return loc[:n],cats[:n],state[:n]


def sig(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def save_array(n,a):
    path=WORK/(n+".npy");tmp=path.with_suffix(".partial")
    with tmp.open("wb") as f: np.save(f,a)
    tmp.replace(path)


def save_npz(n,**kw):
    path=WORK/(n+".npz");tmp=path.with_suffix(".partial")
    with tmp.open("wb") as f: np.savez(f,**kw)
    tmp.replace(path)
    return hashfile(path)


def save_card(n,d):
    for path in (HERE/f"{n}.json",WORK/f"{n}.json"):
        tmp=path.with_suffix(".partial");tmp.write_text(json.dumps(d,indent=2)+"\n");tmp.replace(path)


def factor_moment():
    with np.load(WORK/"source-sample.npz") as sample:
        x=sample["x"]
    moment=np.zeros((WIDTH,WIDTH),"f8")
    for i in range(0,len(x),32768):
        b=x[i:i+32768].astype("f8")
        moment+=b.T@b
    moment/=len(x)
    assert np.isfinite(moment).all() and np.linalg.eigvalsh(moment).min()>-1e-12
    np.testing.assert_allclose(np.sqrt(np.diag(moment)),grab(WORK,"source-scale"),atol=1e-6,rtol=0)
    save_array("source-moment",moment)
    names=[f"{field}_last_{width}" for width in [4,16,64,128] for field in ["history_share","log1p_history_hits"]]
    names.extend(f"history_event_fraction_{k}" for k in (1,2,3,4,5,"other"))
    names.extend(f"history_source_fraction_{k}" for k in (0,1,2,"other"))
    names+=["recency_oldest_scaled","has_history","offered_fraction"]
    names.extend(f"{stat}_minus_slate_mean_f{j}" for stat in ["group_mean","group_max","group_average_relative_rank"] for j in range(1,6))
    assert len(names)==WIDTH
    save_card("features",dict(width=WIDTH,columns=names,supply_only=list(range(20,36)),history_only=list(range(20)),
              training_rms_sha256=hashfile(WORK/"source-scale.npy"),second_moment_sha256=hashfile(WORK/"source-moment.npy"),
              category_mean_sha256=hashfile(WORK/"category-mean.npy")))


def normalize():
    excluded=np.unique(np.concatenate([grab(p,"uid") for s in ("val","test") for p in sorted((SLATES/s).glob("[0-9][0-9][0-9]"))]))
    fs=[];uu=[];part=[];local=[]
    for k in range(512):
        path=SLATES/"train"/f"{k:03d}"
        uid,t,feed=[grab(path,n) for n in ("uid","timestamp","feed")]
        keep=(uid>0)&~np.isin(uid,excluded)&(t<CUTOFF)
        r=np.flatnonzero(keep)
        fs.append(feed[r]);uu.append(uid[r]);part.append(np.full(len(r),k,"i2"));local.append(r)
    fs,uu,part,local=map(np.concatenate,(fs,uu,part,local))
    rng=np.random.default_rng(SEED)
    order=rng.permutation(len(fs))
    buyers,first=np.unique(uu[order],return_index=True);sel=order[first[rng.choice(len(buyers),100000,replace=False)]]
    assert len(np.unique(uu[sel]))==len(np.unique(fs[sel]))==100000
    lib=library();allf=[];allc=[];xs=[];audit=[]
    roster={int(Path(v).name.split("-")[1]):Path(v) for v in json.loads(TRAIN_ROSTER.read_text()).values()}
    for k in range(512):
        path=SLATES/"train"/f"{k:03d}"
        use=sel[part[sel]==k]
        loc,cat,x=project(path,local[use],lib)
        allf.append(grab(path,"feed")[loc]);allc.append(cat.copy());xs.append(x.copy())
        if k%64==0:
            chosen=local[use][:4]
            fields=["item_id","category_id","history__category_id","history__event_type","history__event_source",
                    *[f"f{j}" for j in range(1,6)]]
            raw=pl.read_parquet(roster[k],columns=fields)[chosen]
            for row,value in zip(chosen,raw.iter_rows(named=True),strict=True):
                cc=np.asarray(value["category_id"]);hc=np.asarray(value["history__category_id"][:128])
                ht=np.asarray(value["history__event_type"][:128]);hs=np.asarray(value["history__event_source"][:128])
                xx=np.column_stack([value[f"f{m}"] for m in range(1,6)])
                rr=rankdata(xx,axis=0,method="average")/len(xx)
                for j in np.flatnonzero(loc==row):
                    g=cat[j];m=cc==g;hist=hc==g;h=len(hc);expected=[]
                    for width in (4,16,64,128):
                        num=hist[:width].sum();expected.extend([num/max(1,min(h,width)),np.log1p(num)])
                    expected += [((ht==t)&hist).sum()/max(1,h) for t in range(1,6)]
                    expected += [((~np.isin(ht,[1,2,3,4,5]))&hist).sum()/max(1,h)]
                    expected += [((hs==s)&hist).sum()/max(1,h) for s in range(3)]
                    expected += [((~np.isin(hs,[0,1,2]))&hist).sum()/max(1,h)]
                    rank=np.flatnonzero(hist)
                    expected += [rank[0]/max(1,h-1) if len(rank) else 1,float(len(rank)>0),m.mean()]
                    expected=np.r_[expected,xx[m].mean(0)-xx.mean(0),xx[m].max(0)-xx.mean(0),rr[m].mean(0)-rr.mean(0)]
                    delta=float(np.max(abs(expected-x[j])));assert delta<5e-7,delta;audit.append(delta)
    x,cat,feed=map(np.concatenate,(xs,allc,allf));cnt=np.bincount(cat,minlength=64)
    total=np.zeros((64,WIDTH),"f8");np.add.at(total,cat,x)
    means=np.broadcast_to(x.mean(0,dtype="f8"),(64,WIDTH)).copy()
    means[cnt>0]=total[cnt>0]/cnt[cnt>0,None];means=means.astype("f4")
    centered=x-means[cat]; rms=np.sqrt(np.mean(centered.astype("f8")**2,axis=0)).astype("f4")
    save_array("category-mean",means);save_array("source-scale",rms)
    sha=save_npz("source-sample",f=feed,cat=cat,x=centered)
    save_card("normalization",dict(seed=SEED,cutoff=CUTOFF,source_buyers=len(buyers),sample_buyers=len(sel),
              sample_offered_groups=len(x),sampled_buyers_sha256=sig(np.sort(uu[sel])),known_excluded=int((excluded>0).sum()),
              counts_by_category=cnt.tolist(),sample_sha256=sha,raw_replayed_feeds=32,raw_replayed_categories=len(audit),
              max_raw_error=max(audit),scale=rms.tolist()))
    factor_moment()
    print("normalization",len(x),"raw check",len(audit),max(audit),flush=True)


def official(split):
    means=grab(WORK,"category-mean");lib=library();ff=[];cc=[];xx=[]
    for k in range(64):
        p=SLATES/split/f"{k:03d}";feeds=grab(p,"feed");loc,cat,x=project(p,np.arange(len(feeds)),lib)
        ff.append(feeds[loc]);cc.append(cat.copy());xx.append(x-means[cat])
    f,c,x=map(np.concatenate,(ff,cc,xx));order=np.lexsort((c,f))
    packed=(f.astype("i8")<<8)|c
    assert len(np.unique(packed))==len(f) and np.isfinite(x).all()
    sha=save_npz(split,f=f[order],cat=c[order],x=x[order])
    save_card(split,dict(groups=len(x),feeds=len(np.unique(f)),width=WIDTH,sha256=sha))
    print(split,len(x),flush=True)


def source():
    means=grab(WORK,"category-mean");lib=library()
    wanted={}; need=[]
    for name in TAGS:
        with np.load(SOURCE/f"{name}.npz") as z:
            roster=z["roster"];cat=z["cat"].astype("i8")
        feed=roster[:,[2,2,3,3]]
        keys=(feed.astype("i8")<<8)|cat
        wanted[name]=keys;need.append(keys.ravel())
    need=np.unique(np.concatenate(need)); yf=np.unique(need>>8)
    states=np.full((len(need),WIDTH),np.nan,"f4")
    for k in range(512):
        p=SLATES/"train"/f"{k:03d}";feeds=grab(p,"feed")
        rr=np.flatnonzero(np.isin(feeds,yf))
        if not len(rr):continue
        local,cat,x=project(p,rr,lib);candidate=(feeds[local].astype("i8")<<8)|cat.astype("i8")
        loc=np.searchsorted(need,candidate).clip(0,len(need)-1);keep=need[loc]==candidate
        assert not np.isfinite(states[loc[keep],0]).any()
        states[loc[keep]]=x[keep]-means[cat[keep]]
    assert np.isfinite(states).all()
    info={}
    for name,key in wanted.items():
        a=states[np.searchsorted(need,key)]
        save_array(name,a);info[name]=dict(shape=list(a.shape),sha256=hashfile(WORK/(name+".npy")),
                group_keys_sha256=sig(key))
    save_card("source",info);print(info,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("phase",choices=["normalize","source","val","test","moment"]);a=cli.parse_args()
    WORK.mkdir(exist_ok=True,parents=True)
    if a.phase=="normalize":normalize()
    elif a.phase=="source":source()
    elif a.phase=="moment":factor_moment()
    else:official(a.phase)
