"""Replay all test scores independently from the original parquet and ranking formula."""
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]
CACHE=Path("/tmp/avito-supervised-item-identity")
TEST=Path("/tmp/avito-ml-cup-2026/neural-raw/test")
SHARDS=sorted((TEST/"impressions").glob("*.parquet"))
KEYS=["feed_id","item_id"]
NFEEDS=28595
NROWS=2904806
CUTOFF=1790497920


def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def keys(df):
    return df.select(KEYS).to_numpy()


def stats(f,i,base,result):
    order0=np.lexsort((i,-base,f));order1=np.lexsort((i,-result,f))
    assert np.array_equal(f[order0],f) and np.array_equal(f[order1],f)
    starts,sz=np.unique(f,return_index=True,return_counts=True)[1:]
    rel=np.arange(len(f))-np.repeat(starts,sz)+1
    r0=np.empty(len(f),"i4");r1=r0.copy();r0[order0]=rel;r1[order1]=rel
    changed=(r0!=r1);membership=(r0<=10)!=(r1<=10)
    return dict(feeds=len(sz),rows=len(f),changed_scores=int(np.count_nonzero(base!=result)),
             candidates_changed_rank=int(changed.sum()),feeds_changed_rank=int(np.logical_or.reduceat(changed,starts).sum()),
             feeds_changed_first=int((order0[starts]!=order1[starts]).sum()),
             candidates_entered_top10=int(((r0>10)&(r1<=10)).sum()),
             feeds_changed_top10_members=int(np.logical_or.reduceat(membership,starts).sum()),
             maximum_absolute_rank_displacement=int(abs(r0-r1).max()))


def main():
    assert len(SHARDS)==64
    ref=CACHE/"crossed-context"
    weight=CACHE/"crossed-categories/numeric-transfer/weights.npz"
    vals=np.load(ref/"ref-mean.npy",mmap_mode="r");counts=np.load(ref/"ref-n.npy",mmap_mode="r")
    ids=np.load(ref/"ref-ids.npy",mmap_mode="r")
    lookup=np.full(int(ids.max())+1,-1,"i4");lookup[ids]=np.arange(len(ids),dtype="i4")
    with np.load(weight) as w:
        W=np.column_stack([w[a] for a in ("personal","sham","ordinary","no_f3","same_only")])
    calibration=json.loads((HERE/"official.json").read_text())["sensitivity"]["older_calibration"]
    alpha,rms=calibration["weight"],calibration["rms"]
    assert alpha==1/32 and rms==0.15875502604008332
    frame=[]; max_feature_associative=0.
    for path in SHARDS:
        d=pl.read_parquet(path,columns=["feed_id","item_id","timestamp",*[f"f{k}" for k in range(1,6)]])
        size=d["item_id"].list.len().to_numpy().astype("i8")
        f=np.repeat(d["feed_id"].to_numpy(),size)
        t=np.repeat(d["timestamp"].to_numpy(),size)
        ii=d["item_id"].explode().to_numpy()
        x=np.column_stack([d[f"f{k}"].explode().to_numpy() for k in range(1,6)]).astype("f4")
        starts=np.r_[0,size.cumsum()[:-1]]
        rank=np.empty_like(x)
        for st,n in zip(starts,size):
            rank[st:st+n]=(rankdata(x[st:st+n],method="average",axis=0)/int(n)).astype("f4")
        size=np.repeat(size,size)
        # Match published floating-point boundaries, independent of the staged rank2 table.
        feat=np.column_stack((x,x*x,x==0.,rank,rank*rank,x*rank,
                             rank*(size<=50)[:,None],rank*(size>=120)[:,None])).astype("f4")
        assert (ii>=0).all() and ii.max()<len(lookup)
        j=lookup[ii];assert (j>=0).all()
        residual=feat-vals[j]
        n=counts[j]
        shrink=n/(n+5.)
        correction=((residual@W)[:,0]*shrink).astype("f4")
        # F64 sum of all 40 terms independently checks the orientation and weighting.
        another=np.sum(residual.astype("f8")*W[:,0],axis=1)*shrink
        max_feature_associative=max(max_feature_associative,float(np.max(abs(another-correction))))
        assert np.isfinite(correction).all() and (correction[n==0]==0.).all()
        frame.append(pl.DataFrame(dict(feed_id=f,item_id=ii,t=t,correction=correction,exposure=n)))
    raw=pl.concat(frame).sort(KEYS)
    src=PROJECT/"exact_covisits/recent"
    receipt=json.loads((src/"public-result.json").read_text())
    incumbent=src/receipt["filename"]
    base_sha=digest(incumbent);assert base_sha==receipt["local_sha256"]
    baseline=pl.read_parquet(incumbent)
    template=pl.read_parquet(TEST/"sample_submission.parquet")
    path=HERE/"submission-joint-crossed-numeric-older-calibration.parquet"
    actual=pl.read_parquet(path)
    assert actual.schema==template.schema and actual.select(KEYS).equals(template.select(KEYS))
    assert baseline.select(KEYS).equals(template.select(KEYS))
    original=baseline.sort(KEYS);result=actual.sort(KEYS)
    assert raw.select(KEYS).cast(original.select(KEYS).schema).equals(original.select(KEYS))
    assert raw.select(pl.struct(KEYS).n_unique()).item()==NROWS==len(actual)
    assert raw["feed_id"].n_unique()==NFEEDS
    b=original["score"].to_numpy(); cr=raw["correction"].to_numpy(); out=result["score"].to_numpy()
    score=(b.astype("f8")+alpha*(cr.astype("f8")/rms)).astype("f4")
    assert np.isfinite(out).all() and np.isfinite(score).all()
    missing=raw["exposure"].to_numpy()==0
    assert np.array_equal(score[missing],b[missing])
    mismatches=int((score.view("u4")!=out.view("u4")).sum())
    err=float(abs(score-out).max())
    assert mismatches==0, (mismatches,err)
    f=raw["feed_id"].to_numpy();it=raw["item_id"].to_numpy();pub=raw["t"].to_numpy()<=CUTOFF
    res=dict(input_source="Publisher test parquet, rankings computed per original slate with scipy average rank",
             original_test_shards=len(SHARDS),public_incumbent=receipt["public_ndcg"],weight=alpha,rms=rms,
             unchanged_unsupported_rows=int(missing.sum()),all_stats=stats(f,it,b,out),
             presumed_public_stats=stats(f[pub],it[pub],b[pub],out[pub]),sample_key_order_identical=True,
             max_abs_float32_error=err,bitwise_mismatching_scores=mismatches,
             independent_sum_vs_stored_float32_score_max_error=max_feature_associative,
             incumbent_sha256=base_sha,submission_sha256=digest(path),template_sha256=digest(TEST/"sample_submission.parquet"),
             calibration_sha256=digest(HERE/"official.json"),weights_sha256=digest(weight),
             reference_sha256={n:digest(ref/(n+".npy")) for n in ["ref-n","ref-ids","ref-mean"]})
    dst=HERE/"test_audit.json";temp=dst.with_suffix(".partial");temp.write_text(json.dumps(res,indent=2)+"\n");temp.replace(dst)
    print(res,flush=True)

if __name__=="__main__":main()
