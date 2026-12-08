"""Freeze coefficients on old OOF only and compare future labels to matched supervision controls."""
import argparse
import json
from pathlib import Path
import numpy as np
import polars as pl
from ..choice_expert.evaluate import (KEYS,BINS,FIT_END,TUNE_END,calibration,components,official_scorer,ranked_metrics,transfer)
from ..organic_choices.evaluate import baselines
from experiments.neural_fulltrain_20261117.compare import digest

HERE=Path(__file__).resolve().parent
PRIMARY=("real","now","shuffled")
CONTRAST=("real_minus_now","shuffled_minus_now")


def market_geometry(data):
    from ..market.graph import embeddings,RAW_TRAIN
    with np.load(data) as z:
        held=z['held']
        d={k:z[k][held] for k in ['future_idx','shuffled_idx','now_idx','negative_idx','hist_idx','user','weight']}
    ids=np.column_stack([d['future_idx'],d['now_idx'],d['shuffled_idx'],d['negative_idx']])
    table=embeddings(RAW_TRAIN)
    with np.load('/tmp/avito-f2-entity/basis.npz') as f:U=f['U']
    def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-8)
    totals={}
    chance=float(np.average(1./(1+(d['negative_idx']>=0).sum(1)),weights=d['weight']))
    for left in range(0,len(ids),384):
        sl=slice(left,left+384); idx=ids[sl]; hi=d['hist_idx'][sl]
        h=table[hi.clip(0)].astype('f4');u=d['user'][sl].astype('f4');q=table[idx.clip(0)].astype('f4')
        w=d['weight'][sl].astype('f8')
        for nm,hv,uv,qv in [('raw',h,u,q),('entity',h@U,u@U,q@U),('complement',h-(h@U)@U.T,u-(u@U)@U.T,q-(q@U)@U.T)]:
            ds=(unit(qv)*unit(uv)[:,None,:]).sum(-1)
            dh=(unit(qv)@unit(hv).transpose(0,2,1))
            dh=np.where(hi[:,None,:]>=0,dh,-1).max(-1)
            for metric,a in [('user_cos',ds),('history_max',dh)]:
                fx,nx,sx=a[:,0],a[:,1],a[:,2]
                neg=a[:,3:];mask=idx[:,3:]>=0
                vals=[w.sum(),w@fx,w@nx,w@sx,
                      w@((fx>sx)+.5*(fx==sx)),w@((((fx[:,None]>neg)+.5*(fx[:,None]==neg))*mask).sum(1)/mask.sum(1)),
                      w@((((nx[:,None]>neg)+.5*(nx[:,None]==neg))*mask).sum(1)/mask.sum(1)),
                      w@((neg*mask).sum(1)/mask.sum(1))]
                key=nm+'_'+metric
                if key not in totals:totals[key]=np.zeros(len(vals))
                totals[key]+=vals
    names=['future_mean','now_mean','shuffled_mean','future_vs_donor_pair_accuracy','future_vs_same_market_neg_pair_accuracy','now_vs_same_market_neg_pair_accuracy','same_market_negative_mean']
    return {"n":len(ids),"chance_top1":chance,"geometry":{k:{name:float(x/y[0]) for name,x in zip(names,y[1:])} for k,y in totals.items()}}



def run(work,report):
    raw,fit,_,bas,receipt=baselines()
    pre=pl.read_parquet(work/"predictions.parquet").sort("feed_id","item_id")
    assert set(pre.columns)==set(KEYS+list(PRIMARY))
    assert pre.select(KEYS).cast(raw.select(KEYS).schema).equals(raw.select(KEYS))
    y,f,i,t=[raw[c].to_numpy() for c in ("target","feed_id","item_id","timestamp")]
    source={k:pre[k].to_numpy().astype(float) for k in PRIMARY}
    assert all(np.isfinite(k).all() for k in source.values())
    st,sz=components(f)
    # All networks use the same natural-logit scale, initial weights, negatives and optimization budget.
    # Subtract the raw utilities first; the one-dimensional residual receives the usual OOF normalization.
    for real in ("real","shuffled"):source[real+"_minus_now"]=source[real]-source["now"]
    anchor=bas["choice_release"].astype(float)
    scores={"choice_release":bas["choice_release"],**source};weights={}
    for k,v in source.items():
        scores["release_plus_"+k],weights[k]=calibration(anchor,v,y,f,fit,st,sz)
    bins=json.loads(BINS.read_text())["bins"];judge=official_scorer()
    out={"fit":int(np.unique(f[fit]).size),"training":json.loads((work/"training.json").read_text()),
        "source_sha256":digest(work/"predictions.parquet"),"weights":weights,"waves":{}}
    for wave,sel in (("early",(t>FIT_END)&(t<=TUNE_END)),("late",t>TUNE_END),("pooled",t>FIT_END)):
        yy,ff,ii=y[sel],f[sel],i[sel];ns=components(ff)[1]
        assert len(ns)=={"early":2069,"late":4811,"pooled":6880}[wave]
        nd={};top={}
        for name,s in scores.items():
            v=s[sel]
            nd[name],top[name]=ranked_metrics(v,ff,ii,yy)
            if wave!="pooled" and (name=="choice_release" or name.startswith("release_plus_")):
                check=judge(pl.DataFrame({"feed_id":ff,"target":yy,"score":v.astype("f4")}))
                np.testing.assert_allclose(float(nd[name].mean()),check["ndcg"],atol=1e-12,rtol=0)
        np.testing.assert_allclose(nd["choice_release"].mean(),receipt["waves"][wave]["metrics"]["add_personal_vs_intrinsic"]["ndcg"],rtol=0,atol=1e-12)
        def compare(a,b):
            d=nd[a]-nd[b]
            return {"delta_ndcg":float(d.mean()),"delta_public_length_weights":transfer(d,ns,bins),
                    "feeds_helped":int((d>1e-12).sum()),"feeds_harmed":int((d< -1e-12).sum()),
                    "top1_fixed":int(((yy[top[a]]>0)&(yy[top[b]]==0)).sum()),
                    "top1_lost":int(((yy[top[b]]>0)&(yy[top[a]]==0)).sum())}
        comp={k+"_vs_release":compare("release_plus_"+k,"choice_release") for k in (*PRIMARY,*CONTRAST)}
        comp["real_vs_now"]=compare("release_plus_real","release_plus_now")
        comp["real_vs_shuffled"]=compare("release_plus_real","release_plus_shuffled")
        comp["contrast_real_vs_contrast_shuffle"]=compare("release_plus_real_minus_now","release_plus_shuffled_minus_now")
        out["waves"][wave]={"feeds":len(ns),"ndcg":{k:float(v.mean()) for k,v in nd.items()},"comparisons":comp}
        print(wave,{k:round(comp[k]["delta_ndcg"],7) for k in ("real_vs_release","real_vs_now","real_vs_shuffled","real_minus_now_vs_release","contrast_real_vs_contrast_shuffle")},flush=True)
    report.mkdir(parents=True,exist_ok=True);(report/"results.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,required=True);p.add_argument("--report-dir",type=Path,required=True)
    p.add_argument("--geometry-data",type=Path,help="Compute a post-hoc explanation on source-held, without reading any official wave targets")
    a=p.parse_args()
    if a.geometry_data:
        a.report_dir.mkdir(parents=True,exist_ok=True)
        (a.report_dir/"source_geometry.json").write_text(json.dumps(market_geometry(a.geometry_data),indent=2)+"\n")
    else:run(a.work,a.report_dir)
