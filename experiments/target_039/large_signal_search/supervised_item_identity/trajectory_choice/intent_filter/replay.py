"""Independent NumPy recovery of both order-invariant features on full slates."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path.cwd()
HERE = ROOT / "experiments/target_039/large_signal_search/supervised_item_identity/trajectory_choice/intent_filter"
STAGED = Path("/tmp/avito-supervised-item-identity/trajectory-choice")
BASE = ROOT / "experiments/target_039/large_signal_search/exact_covisits/recent/submission-choice-covisits-two-periods.parquet"
TEMPLATE = Path("/tmp/avito-ml-cup-2026/neural-raw/test/sample_submission.parquet")
OUTPUT = HERE / "submission-history-competitive-share.parquet"
KEYS = ["feed_id","item_id"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def fields(group):
    path=STAGED/group
    data={k:np.load(path/(k+".npy"),mmap_mode="r") for k in ("cos","match","feed","item","hlen","feed_key","ctx")}
    start,size=np.unique(data["feed"],return_index=True,return_counts=True)[1:]
    np.testing.assert_array_equal(data["feed"][start],data["feed_key"])
    assert (np.diff(data["feed"])>=0).all()
    assert np.all((data["feed"][1:]!=data["feed"][:-1])|(data["item"][1:]>data["item"][:-1]))
    np.testing.assert_array_equal(data["ctx"],np.repeat(np.arange(len(size)),size))
    values=np.zeros((len(data["feed"]),2),dtype=np.float32)
    for g,(i,n,h) in enumerate(zip(start,size,data["hlen"],strict=True)):
        if h==0:
            continue
        rows=slice(i,i+n)
        q=np.asarray(data["cos"][rows,:h],dtype=np.float64)
        ok=q!=-128
        mean=np.sum(q,axis=0,where=ok)/ok.sum(0).clip(1)
        odds=np.exp(5*(np.where(ok,q,mean)/127))
        cat=(data["match"][rows,:h]&1)!=0
        for j,like in enumerate((odds,odds*np.where(cat,3,1))):
            # Mean propensity across all candidate ads for each past event is one.
            scaled=like / like.mean(axis=0,keepdims=True)
            values[rows,j]=np.log(scaled.mean(axis=1))
    assert np.isfinite(values).all()
    return data,values


def check_val():
    d,x=fields("val")
    raw=np.load(STAGED/"intent-filter/val.npy",mmap_mode="r")[:,0,::4]
    np.testing.assert_allclose(x,raw,atol=1e-6,rtol=1e-6)
    return dict(rows=len(x),feeds=len(d["feed_key"]),max_abs=np.abs(x-raw).max(axis=0).tolist(),
                exactly_equal_by_feature=(x==raw).sum(0).tolist(),features_approximate_uniform_slates=bool(np.all(np.abs(x[raw==0])<1e-6)))


def check_test():
    d,x=fields("test")
    weights=np.array(json.loads((HERE/"target.json").read_text())["weights"]["bag"],dtype=np.float64)
    base=pl.read_parquet(BASE).sort(KEYS)
    assembled=pl.read_parquet(OUTPUT)
    template=pl.read_parquet(TEMPLATE,columns=KEYS)
    assert len(template)==len(assembled)==len(base)==2_904_806
    assert len(d["feed_key"])==28_595
    assert assembled.columns==["feed_id","item_id","score"]
    assert assembled.schema["score"]==pl.Float32
    np.testing.assert_array_equal(assembled.select(KEYS).to_numpy(),template.to_numpy())
    got=assembled.sort(KEYS)
    for k,v in zip(KEYS,("feed","item")):
        np.testing.assert_array_equal(got[k].to_numpy(),d[v])
        np.testing.assert_array_equal(base[k].to_numpy(),d[v])
    expected=(base["score"].to_numpy().astype('f8')+x.astype('f8')@weights).astype('f4')
    result=got["score"].to_numpy()
    assert np.isfinite(expected).all() and np.isfinite(result).all()
    np.testing.assert_allclose(expected,result,rtol=1e-7,atol=1e-7)
    delta=np.abs(expected.astype('f8')-result)
    return dict(rows=len(expected),feeds=len(d["feed_key"]),sample_order_exact=True,keys_unique=True,finite=True,
                expected_score_sha256=hashlib.sha256(expected.tobytes()).hexdigest(),
                sorted_observed_score_sha256=hashlib.sha256(result.tobytes()).hexdigest(),
                scores_bit_identical=int(np.count_nonzero(expected.view('u4')==result.view('u4'))),maximum_absolute_score_error=float(delta.max()),
                different_score_indices=np.flatnonzero(delta).tolist()[:10],
                changed_from_incumbent=int(np.count_nonzero(result!=base["score"].to_numpy())),weights=weights.tolist(),
                incumbent_sha256=digest(BASE),template_sha256=digest(TEMPLATE),artifact_sha256=digest(OUTPUT),
                staged_dataset_sha256=digest(STAGED/"test/dataset.json"),fit_report_sha256=digest(HERE/"target.json"))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("set",choices=["val","all"])
    args=parser.parse_args()
    result={"val":check_val()}
    if args.set=="all":
        result["test"]=check_test()
        path=HERE/"audit.json";temp=path.with_suffix(".partial")
        temp.write_text(json.dumps(result,indent=2)+"\n")
        os.replace(temp,path)
    print(json.dumps(result,indent=2),flush=True)
