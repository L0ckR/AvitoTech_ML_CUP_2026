"""Rebuild the two honest buyer directions in double precision from posted vectors."""
import json
import numpy as np

from .extract import query_context
from .stage import BANK,QUERY,HERE,WORK,onefile
import polars as pl


def halves(uid):
    x=uid.astype("u4")^np.uint32(127735)
    x=(x^(x>>16))*np.uint32(0x7feb352d)
    x=(x^(x>>15))*np.uint32(0x846ca68b)
    return ((x^(x>>16))&1).astype("i4")


def plane(a,b):
    ma,mb=a.mean(0),b.mean(0)
    var=(((a-ma)**2).sum(0)+((b-mb)**2).sum(0))/(len(a)+len(b)-2)
    w=(ma-mb)/(1/32+var)
    norm=np.linalg.norm(w)
    return (w/norm if norm else w),.5*(ma+mb)


def main():
    data=onefile(WORK,"separation-val")
    terms=onefile(QUERY,"query_item");off=onefile(QUERY,"query_off")
    eligible=np.flatnonzero((data[:,2]>0)&(data[:,8]>0))
    rows=np.sort(np.random.default_rng(291936).choice(eligible,128,replace=False))
    q=np.searchsorted(off[1:],rows,side="right")
    feeds=pl.read_parquet(QUERY/"witness.parquet",columns=["feed_id"])["feed_id"].to_numpy()[off[:-1]]
    unique,replay=np.unique(feeds[q],return_inverse=True)
    long,short,_,_=query_context("val",unique)
    dp,dd,sp,sd=[onefile(BANK,k) for k in ("demand-ptr","demand-doc","shown-ptr","shown-doc")]
    valid=onefile(WORK,"event-valid");uid=onefile(BANK,"source-uid")
    users,events,ctx=[onefile(WORK,k) for k in ("donor-vector","event-state","donor-state")]
    err=0.;counts=[]
    for j,row in enumerate(rows):
        t=int(terms[row])
        ia=np.arange(dp[t],dp[t+1])
        da=dd[ia]; db=sd[sp[t]:sp[t+1]]
        overlap=np.intersect1d(da,db,assume_unique=True)
        ia=ia[~np.isin(da,overlap)];da=dd[ia];db=db[~np.isin(db,overlap)]
        for mode,v in enumerate((long[replay[j]],short[replay[j]])):
            a,ua=(users[da],uid[da]) if mode==0 else (events[ia][valid[ia]>0],uid[da][valid[ia]>0])
            b,ub=(users[db],uid[db]) if mode==0 else (ctx[db],uid[db])
            used=a.any(1);a,ua=a[used].astype("f8")/127,ua[used]
            used=b.any(1);b,ub=b[used].astype("f8")/127,ub[used]
            wa=halves(ua);wb=halves(ub)
            w0,_=plane(a[wa==0],b[wb==0]);w1,_=plane(a[wa==1],b[wb==1]);w,mid=plane(a,b)
            e=2/(1/len(a)+1/len(b))
            z=np.array([np.dot(v.astype("f8")/127-mid,w)*e/(6+e),np.dot(w0,w1),1.])
            actual=data[row,mode*6:mode*6+3]
            err=max(err,float(np.abs(actual-z).max()))
            counts.append((len(a),len(b)))
    assert err<1.5e-6
    report=dict(independently_checked_supported_rows=len(rows),channels_checked=len(counts)*3,
                max_abs_error=err,case_vectors=int(np.array(counts)[:,0].sum()),
                shown_vectors=int(np.array(counts)[:,1].sum()))
    (HERE/"separation-audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


if __name__=="__main__":main()
