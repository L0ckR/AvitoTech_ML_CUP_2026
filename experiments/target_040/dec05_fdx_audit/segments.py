"""Locate score differences to published G3 aggregate segments on exactly the same validation feeds."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from avito_ranker.data.flatten import read_flat,read_feeds

from ..dec04_readout.ridge import digest, score, zscore
from ..dec05_archived_adapters.replay import OUT as ARCHIVE
from ..dec05_history_choice.evaluate import NATIVE,teacher_members
from ..dec05_student_views.evaluate import ANCHOR,SOURCE,OUT as VIEWS
from ..dec05_teacher_gate.trees import matrix,OUT as TREE

SRC=Path("experiments/target_039/large_signal_search/retrieved_history_ranker/weight_average/segment_gap")
DEST=NATIVE.parent/"dec05_fdx_audit"


def groups(v,y):
    n=v["M"].to_numpy()
    uid=v["user_id"].to_numpy()
    h=v["H"].to_numpy()
    c=read_flat("val","cand_category_id")
    f3=read_flat("val","cand_f3")
    hc=read_flat("val","hist_category_id")
    count=v.select("feed_id").join(pl.read_parquet(SRC/"count-segments.parquet"),on="feed_id",validate="1:1",maintain_order="left")
    if count.null_count().sum_horizontal().item()!=0:
        raise ValueError("Missing validation reference counts")
    tr=count["train_feeds"].to_numpy()
    freq=count["highest_positive_history_count"].to_numpy()
    hs=v["hist_off"].to_numpy()
    co=v["cand_off"].to_numpy()
    np.testing.assert_array_equal(co,n.cumsum()-n)
    pos=np.add.reduceat(y,co)
    novel,rank=np.zeros(len(v),"i4"),np.zeros(len(v),"i4")
    for j in range(len(n)):
        candidates=slice(co[j],co[j]+n[j])
        history=hc[hs[j]:hs[j]+h[j]]
        cc=c[candidates]
        cats,first=np.unique(cc,return_index=True)
        chosen=np.unique(cc[y[candidates]>0])
        ix=np.flatnonzero(np.isin(history,chosen))
        novel[j]=ix[0] if len(ix) else 1000000
        features=f3[candidates][first]
        rank[j]=np.sum(features>features[np.isin(cats,chosen)].max())
    bins={
        "M":np.select([n<=10,n<=25,n<=50,n<=100,n<=200],["005-10","011-25","026-50","051-100","101-200"],"201-300"),
        "H":np.select([h==0,h<20,h<64,h<192,h<256],["0","1-19","20-63","64-191","192-255"],"256"),
        "user":np.select([uid==0,tr==0,tr==1,tr<=4],["uid0","tr0","tr1","tr2-4"],"tr5+"),
        "npos [L]":np.select([pos==1,pos==2,pos<=5],["1","2","3-5"],"6+"),
        "pos cat novelty [L]":np.select([novel<8,novel<32,novel<1000000],["last8","h8-31","h>=32"],"never"),
        "pos f3 cat rank [L]":np.select([rank==0,rank==1,rank==2,rank<=5],["#1","#2","#3","#4-6"],"#7+"),
        "pos popularity luo (max) [L]":np.select([freq==0,freq<=10,freq<=100,freq<=1000],["0","1-10","11-100","101-1000"],">1000")}
    return bins,~count["later_snapshot"].to_numpy().astype(bool)


def main():
    v=read_feeds("val")
    n=v["M"].to_numpy()
    y=read_flat("val","cand_target")
    bins,hold=groups(v,y)
    if hold.sum()!=14306:
        raise ValueError("Different published comparison subset")
    x,_,native,features,_=matrix("val",v,teacher_members("val"))
    model=lgb.Booster(model_file=str(TREE/"residual.lgb"))
    assert model.feature_name()==features
    d=zscore(native+model.predict(x,num_threads=2).astype("f4"),n)-zscore(native,n)
    del x
    a=zscore(zscore(np.load(SOURCE/"early-val.npy"),n),n)
    strict=.875*zscore(np.load(ANCHOR/"oof.npy"),n)+.125*a+.125*d
    archive=zscore(np.load(ARCHIVE/"oof.npy"),n)
    vals={}
    for name,p in (("bounded",strict),("archive",archive)):
        loc=VIEWS/("stochastic-bounded" if name=="bounded" else "stochastic-archive")
        def z(k):
            return zscore(np.load(loc/f"{k}-val.npy"),n)
        vals[name]=score(n,y,p+.125*(z("log_mean_probability")-z("deterministic")))
        check=json.loads((loc/"results.json").read_text())["oof"]["fixed"]
        np.testing.assert_allclose(vals[name].mean(),check,atol=2e-10,rtol=0)
    vals["bounded_train_only"]=score(n,y,np.load(NATIVE/"distilled/exam-student/source-val.npy"))
    vals["archive_train_only"]=score(n,y,np.load(".cache/target040/fdx-pilot-all/fdx-val.npy"))
    author=pl.read_csv(SRC/"segments_G3.csv")
    summary={"author_sha256":digest(SRC/"segments_G3.csv"),"matched_feeds":int(hold.sum()),"all":{k:float(vv.mean()) for k,vv in vals.items()},
             "reference":"G3 ensemble with and without its validation fine-tune, published group means only","segments":{}}
    for group,levels in bins.items():
        records=[]
        for r in author.filter(pl.col("seg")==group).iter_rows(named=True):
            use=hold & (levels==r["bucket"])
            if use.sum()!=r["n"]:
                raise ValueError(f"{group} {r['bucket']}: official segment count {r['n']}, observed {use.sum()}")
            elem={"bucket":r["bucket"],"n":r["n"],"author":r["G3"],"author_train_only":r["G3"]-r["FThalf G3-G3to"]}
            for k,vv in vals.items():
                ref=elem["author_train_only" if k.endswith("train_only") else "author"]
                obs=float(vv[use].mean())
                elem[k]=obs
                elem[k+"_overall_gap_contribution"]=float((ref-obs)*use.sum()/len(v))
            records.append(elem)
        if sum(r["n"] for r in records)!=hold.sum():raise ValueError("Missing author bucket")
        summary["segments"][group]=records
    out=DEST/"segment_comparison.json"
    out.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    for k,records in summary["segments"].items():
        print(k,[(r["bucket"],round(r["bounded_overall_gap_contribution"],5),round(r["archive_overall_gap_contribution"],5)) for r in records],flush=True)


if __name__=="__main__":
    main()
