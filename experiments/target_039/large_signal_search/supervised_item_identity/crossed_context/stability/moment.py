"""Fit the penalty for singleton deployment directions using unlabeled, past train displays."""
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata

from ..fields import features, WIDTH, WORK
from ..reference import SLATES, grab, locate, mapping, reducer, hashfile, TRAIN_ROSTER

HERE=Path(__file__).resolve().parent
CUT=1789344000
END=1789689600
SEED=462398


def roster(banned):
    feed=[];buyer=[];parts=[];rows=[]
    for i in range(512):
        p=SLATES/"train"/f"{i:03d}"
        uid,t=grab(p,"uid"),grab(p,"timestamp")
        ok=(t>=CUT)&(t<END)&(uid>0)&~np.isin(uid,banned)
        rr=np.flatnonzero(ok)
        feed.append(grab(p,"feed")[rr]);buyer.append(uid[rr]);parts.append(np.full(len(rr),i,"i2"));rows.append(rr)
    feed,buyer,parts,rows=map(np.concatenate,(feed,buyer,parts,rows))
    rng=np.random.default_rng(SEED)
    order=rng.permutation(len(feed))
    distinct,first=np.unique(buyer[order],return_index=True)
    users=rng.choice(len(distinct),min(len(distinct),100000),replace=False)
    chosen=order[first[users]]
    assert len(chosen)==len(np.unique(buyer[chosen]))==len(np.unique(feed[chosen]))==100000
    return feed[chosen],buyer[chosen],parts[chosen],rows[chosen],dict(eligible_feeds=len(feed),eligible_buyers=len(distinct))


def sample_parts(banned):
    feeds,buyers,part,g,card=roster(banned)
    fval=[];item=[];origin=[];mins=[];maxs=[]
    raw_checks=[]
    roster_files={int(Path(v).name.split("-")[1]):Path(v) for v in json.loads(TRAIN_ROSTER.read_text()).values()}
    for num in range(512):
        ii=np.flatnonzero(part==num);local=g[ii]
        rng=np.random.default_rng(SEED+19843*num)
        p=SLATES/"train"/f"{num:03d}"
        n=grab(p,"size")[local].astype("i8")
        assert (n>=3).all()
        first=rng.integers(n);second=rng.integers(n-1)
        second+=(second>=first)
        third=rng.integers(n-2);lo=np.minimum(first,second);hi=np.maximum(first,second)
        third+=(third>=lo);third+=(third>=hi)
        slots=np.stack((first,second,third),axis=1)
        assert (first!=second).all() and (first!=third).all() and (second!=third).all()
        rows=(grab(p,"offset")[local,None]+slots).ravel()
        sz=np.repeat(n,3).astype("f4")
        x=grab(p,"x")[rows];r=grab(p,"rank2")[rows].astype("f4")/(2*sz[:,None])
        ft=features(x,r,sz);iid=grab(p,"iid")[rows];t=grab(p,"timestamp")[local]
        fval.append(ft);item.append(iid);origin.append(np.repeat(feeds[ii],3))
        mins.append(int(t.min()));maxs.append(int(t.max()))
        if num%32==0:
            kk=np.arange(min(len(local),5))
            d=pl.read_parquet(roster_files[num],columns=["user_id","feed_id","timestamp","item_id",
                  *[f"f{j}" for j in range(1,6)]])[local[kk]]
            for k,raw in zip(kk,d.iter_rows(named=True),strict=True):
                assert raw["user_id"]==buyers[ii[k]] and raw["feed_id"]==feeds[ii[k]] and raw["timestamp"]==t[k]
                xx=np.array([raw[f"f{j}"] for j in range(1,6)],dtype="f4").T
                rr=(rankdata(xx,axis=0,method="average")/len(xx)).astype("f4")
                sl=slots[k]
                np.testing.assert_array_equal(features(xx[sl],rr[sl],np.full(3,len(xx))),ft[3*k:3*k+3])
                np.testing.assert_array_equal(np.array(raw["item_id"])[sl],iid[3*k:3*k+3])
                raw_checks.extend([int(iid[3*k+v]) for v in range(3)])
    card.update(sampled_buyers=len(buyers),sampled_feeds=len(feeds),sampled_rows=3*len(feeds),
                time_bounds=[min(mins),max(maxs)],raw_candidate_checks=len(raw_checks),
                raw_check_shards=16,sampled_uid_sha256=hashlib.sha256(np.sort(buyers).tobytes()).hexdigest())
    return np.concatenate(fval),np.concatenate(item),np.concatenate(origin),card


def historical(ids,banned):
    lut=mapping(ids,"i4");dll=reducer()
    cnt=np.zeros(len(ids),"i4");sums=np.zeros((len(ids),WIDTH),"f8")
    earliest=END;latest=0;used=0;eligible_feeds=0
    for num in range(512):
        p=SLATES/"train"/f"{num:03d}"
        uid,t,sz,iid=[grab(p,x) for x in ("uid","timestamp","size","iid")]
        ok=(uid>0)&(t<CUT)&~np.isin(uid,banned)
        earliest=min(earliest,int(t[ok].min()));latest=max(latest,int(t[ok].max()))
        used+=int(sz[ok].sum());eligible_feeds+=int(ok.sum())
        jj=locate(lut,iid);rows=np.flatnonzero((jj>=0)&np.repeat(ok,sz))
        size=np.repeat(sz,sz)[rows]
        r=grab(p,"rank2")[rows].astype("f4")/(2*size[:,None].astype("f4"))
        ft=features(grab(p,"x")[rows],r,size);idx=jj[rows]
        dll.add_rows(len(rows),idx.ctypes.data,ft.ctypes.data,sums.ctypes.data,cnt.ctypes.data)
    card=dict(eligible_feeds=eligible_feeds,eligible_candidate_rows=used,matched_rows=int(cnt.sum()),
              unique_sample_items=len(ids),sample_items_previously_offered=int(np.sum(cnt>0)),
              time_bounds=[earliest,latest])
    return sums/np.maximum(cnt[:,None],1),cnt,card


def main():
    valtest=[p for split in ("val","test") for p in sorted((SLATES/split).glob("[0-9][0-9][0-9]"))]
    assert len(valtest)==128
    banned=np.unique(np.concatenate([grab(p,"uid") for p in valtest]));banned=banned[banned>0]
    assert len(banned)==40956
    current,ii,fd,cur=sample_parts(banned)
    ids,idx=np.unique(ii,return_inverse=True)
    means,n,earlier=historical(ids,banned)
    prior=n[idx];keep=prior>0;dd=prior[keep].astype("f8")
    z=(current[keep].astype("f8")-means[idx[keep]])*(dd/(dd+5.))[:,None]
    assert earlier["time_bounds"][1]<CUT<=cur["time_bounds"][0] and cur["time_bounds"][1]<END
    moment=z.T@z/len(z)
    assert np.isfinite(moment).all() and np.linalg.eigvalsh(moment).min()>-1e-12
    block=np.zeros((WIDTH,WIDTH),"f8")
    for a in np.array_split(z,17):block+=a.T@a
    np.testing.assert_allclose(block/len(z),moment,rtol=2e-13,atol=3e-15)
    out=WORK/"source-moment.npy"
    with out.with_suffix(".partial").open("wb") as f:np.save(f,moment)
    out.with_suffix(".partial").replace(out)
    dd=np.sqrt(np.diag(moment))
    card=dict(seed=SEED,moment_source="Uncentered second moment over supported candidate rows.",
              source_cut=CUT,source_end_exclusive=END,banned_known_users=len(banned),
              prior=earlier,later=cur,supported_rows=len(z),supported_feeds_and_buyers=len(np.unique(fd[keep])),
              supported_degrees=np.quantile(prior[keep],[0,.1,.5,.9,.99,1]).tolist(),
              coordinate_rms=dd.tolist(),eigenvalues=np.linalg.eigvalsh(moment).tolist(),
              blocked_numeric_replay_error=float(np.max(abs(block/len(z)-moment))),sha256=hashfile(out))
    for dest in (HERE/"moment.json",WORK/"source-moment.json"):
        tmp=dest.with_suffix(".partial");tmp.write_text(json.dumps(card,indent=2)+"\n");tmp.replace(dest)
    print(earlier,cur,len(z),dd.tolist(),card["sha256"],flush=True)

if __name__=="__main__":main()
