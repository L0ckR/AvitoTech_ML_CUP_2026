"""Evaluate matched sequential ranking models on all candidates with a protected blend."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from ..target_guided_updates.consensus.evaluate import inputs
from ..target_guided_updates.evaluate import FIT_END, GRID, TUNE_END, assess, compare, components, digest, merge, official_scorer, per_feed_ndcg

HERE=Path(__file__).resolve().parent
PRED=Path("/tmp/avito-sequential-transducer/predictions")
ARMS=("hstu","softmax","hstu_noaux")
KEYS=("feed_id","item_id")


def scores(arm,seed,stage,required,all_keys,prediction_dir):
    path=prediction_dir/f"{arm}-{seed}-{stage}.parquet"
    scan=pl.scan_parquet(path)
    has_labels="target" in scan.collect_schema()
    rows=scan.select(*KEYS,"score",*(["target"] if has_labels else [])).collect()
    assert rows.null_count().to_numpy().sum()==0 and rows["score"].dtype in (pl.Float32,pl.Float64)
    assert len(rows.unique(list(KEYS)))==len(rows) and rows["score"].is_finite().all()
    # Complete validation or the exact designated recipients, with optional raw-label replay.
    canonical=required if len(rows)==len(required) else all_keys
    cols=[*KEYS,*(["target"] if has_labels else [])]
    ref=canonical.select(cols)
    assert len(rows)==len(ref) and rows.select(cols).sort(*KEYS).cast(ref.schema).equals(ref)
    required=required.select(KEYS)
    frame=required.join(rows,on=list(KEYS),how="left",validate="1:1",maintain_order="left")
    assert frame.select(KEYS).equals(required) and not frame["score"].null_count()
    return frame["score"].to_numpy().astype("f4"), {"sha256":digest(path),"exported_rows":len(rows),"all_exported_targets_checked":has_labels}


def reference_scores(frame,scores,judge):
    f,i,y=(frame[k] for k in ("f","i","y"))
    return {k:assess(v,f,i,y,judge) for k,v in scores.items()}


def measurements(stats,name,ref,y,feed_mask,cand_mask):
    def subset(v):
        return {"rank":v["rank"][cand_mask],"ndcg":v["ndcg"][feed_mask],"top":v["top"][feed_mask]}
    from_comp=stats[ref]
    to_comp=stats[name]
    # For a length segment, global top indices still refer to the full wave's target array.
    def comp_with_local_tops(v):
        sub=subset(v)
        sub["top"]=np.searchsorted(np.flatnonzero(cand_mask),sub["top"])
        return sub
    a,b=map(comp_with_local_tops,(to_comp,from_comp))
    return {"ndcg":float(a["ndcg"].mean()),"reference_ndcg":float(b["ndcg"].mean()),
            **compare(a,b,y[cand_mask])}


def evaluate(seeds,stage,arms=ARMS,shards=512,prediction_dir=None):
    if prediction_dir is None: prediction_dir=PRED if shards==512 else PRED/str(shards)
    d,previous=inputs()
    required=d["prior"] | (d["t"]>FIT_END)
    key=pl.DataFrame({"feed_id":d["f"][required],"item_id":d["i"][required],"target":d["y"][required]})
    all_keys=pl.DataFrame({"feed_id":d["f"],"item_id":d["i"],"target":d["y"]})
    f,i,t,y,b,cal=(d[k][required] for k in ("f","i","t","y","b","prior"))
    start,n=components(f)
    assert cal[start].sum()==2524 and n.min()>=5
    merged={};calibration={};provenance={}
    for arm in arms:
        scaled=[]
        for seed in seeds:
            raw,meta=scores(arm,seed,stage,key,all_keys,prediction_dir)
            values=raw.astype("f8")
            values-=np.repeat(np.add.reduceat(values,start)/n,n)
            sd=float(values[cal].std())
            assert np.isfinite(sd)
            scaled.append(values/max(sd,1e-8))
            provenance[f"{arm}-{seed}"]={**meta,"calibration_within_slate_scale":sd}
        shape=np.mean(scaled,axis=0,dtype="f8")
        merged[arm+"_native"]=raw if len(seeds)==1 else shape.astype("f4")
        objective=[float(per_feed_ndcg(f[cal],y[cal],merge(b[cal],shape[cal],a))[1].mean()) for a in GRID]
        weight=GRID[int(np.argmax(objective))]
        calibration[arm]={"weight":weight,"ndcg_grid":objective}
        merged[arm+"_blend"]=merge(b,shape,weight)
    merged["base"]=b
    output={}
    for wave,mask in (("early",(t>FIT_END)&(t<=TUNE_END)),("late",t>TUNE_END)):
        ff,ii,yy=f[mask],i[mask],y[mask]
        _,count=components(ff)
        assert len(count)=={"early":2069,"late":4811}[wave]
        stats=reference_scores(dict(f=ff,i=ii,y=yy),{k:v[mask] for k,v in merged.items()},official_scorer())
        details={}
        for keyseg,use in (("all",count>0),("5_50",count<=50),("51_119",(count>=51)&(count<120)),("120_plus",count>=120)):
            cm=np.repeat(use,count)
            row={"feeds":int(use.sum()),"candidates":int(cm.sum()),"comparisons":{}}
            for phase in ("native","blend"):
                pairs=[(arm+"_"+phase,"base") for arm in arms]
                pairs.extend([("hstu_"+phase,ctrl+"_"+phase) for ctrl in arms if ctrl!="hstu"])
                for name,ref in pairs:
                    row["comparisons"][name+"_vs_"+ref]=measurements(stats,name,ref,yy,use,cm)
            details[keyseg]=row
        output[wave]=details
        print(stage,seeds,wave,{k:round(x["delta"],7) for k,x in details["all"]["comparisons"].items()},flush=True)
    contrast=["hstu_blend_vs_base"]+["hstu_blend_vs_"+arm+"_blend" for arm in arms if arm!="hstu"]
    passes=all(output[w]["all"]["comparisons"][key]["delta"]>0 for w in output for key in contrast)
    result=dict(stage=stage,seeds=seeds,arms=arms,shards=shards,prediction_directory=str(prediction_dir),source=provenance,prior_sha256=previous["prior_sha256"],
                judge_sha256=previous["judge_sha256"],grid=GRID,calibration=calibration,
                waves=output,beats_base_and_control_both=passes)
    tag="-".join(map(str,seeds))+("" if tuple(arms)==ARMS else "-"+("+".join(arms)))
    (HERE/f"evaluation-{shards}-{stage}-{tag}.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,nargs="+",default=[42])
    p.add_argument("--stage",choices=("source","adapt"),nargs="+",required=True)
    p.add_argument("--arms",choices=ARMS,nargs="+",default=list(ARMS))
    p.add_argument("--shards",type=int,choices=(16,128,512),default=512)
    p.add_argument("--prediction-dir",type=Path)
    a=p.parse_args()
    if len(a.seed)!=len(set(a.seed)): p.error("Seeds must be distinct")
    if "hstu" not in a.arms or len(set(a.arms))!=len(a.arms): p.error("Distinct arms including hstu are required")
    for stage in dict.fromkeys(a.stage): evaluate(a.seed,stage,a.arms,a.shards,a.prediction_dir)
