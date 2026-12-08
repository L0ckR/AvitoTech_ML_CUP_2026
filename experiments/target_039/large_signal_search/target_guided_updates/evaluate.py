"""Independently evaluate fixed and early-calibrated score differences from all four arms."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest, per_feed_ndcg
from experiments.target_039.position_permutation.refit.evaluate import OFFICIAL, official_scorer
from ..balanced_topic_trials.stage import current
from ..choice_expert.evaluate import FIT_END, TUNE_END, components
from ..paired_response_transfer.audit.check import CACHE as PRIOR

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-target-guided-updates")
SUP = Path("/tmp/avito-supervised-tower-choices")
RAW = Path("/tmp/avito-model-plan/real_val/impressions")
SOURCE_MANIFEST = Path("/tmp/avito-prospective-choices/inventory.json")
ARMS = ("real", "shuffled", "uniform", "target_only")
SEEDS = (42, 666)
GRID = (0., 1/16, 1/8, 1/4, .5, .75, 1., 1.5, 2., 3., 4.)


def save(name, obj):
    (HERE / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def sup(part, key):
    return np.load(SUP / part / (key+".npy"), mmap_mode="r")


def provenance():
    file = PRIOR/"prep.npz"
    with np.load(file) as archive:
        d = {k:archive[k] for k in ("f","i","t","y","b","prior")}
    f,i,t,y,b,cal = (d[k] for k in ("f","i","t","y","b","prior"))
    rows = (pl.scan_parquet(str(RAW/"*.parquet")).select("feed_id","item_id","target","timestamp","user_id")
            .explode("item_id","target").sort("feed_id","item_id").collect())
    for k, v in (("feed_id",f),("item_id",i),("target",y),("timestamp",t)):
        np.testing.assert_array_equal(rows[k].to_numpy(),v)
    assert not rows.select("feed_id","item_id").is_duplicated().any()
    start, size=components(f)
    user=rows["user_id"].to_numpy()[start]
    for field, val in (("size",size),("feed",f[start]),("item",i),("target",y),("timestamp",t[start]),("uid",user)):
        np.testing.assert_array_equal(sup("val",field),val)
    assert np.array_equal(np.repeat(cal[start],size), cal)
    t0=t[start]
    outside=t0>FIT_END
    old=~outside & ~((user>0)&np.isin(user,user[outside&(user>0)]))
    threshold=np.sort(t0[old])[old.sum()*2//3]
    expected_cal=old&(t0>=threshold)
    np.testing.assert_array_equal(cal[start],expected_cal)
    train=old&(t0<threshold)&~np.isin(user,user[expected_cal&(user>0)])
    assert old.sum()==7533 and expected_cal.sum()==2524 and train.sum()==5006
    assert t0[train].max()<t0[expected_cal].min()<=t0[expected_cal].max()<t0[outside].min()
    assert not np.intersect1d(user[train&(user>0)],user[expected_cal&(user>0)]).size
    keys, public=current()
    assert keys.cast(rows.select("feed_id","item_id").schema).equals(rows.select("feed_id","item_id"))
    np.testing.assert_array_equal(b[t>FIT_END],public[t>FIT_END])
    su,st,sz,sf=[sup("source",k) for k in ("uid","timestamp","size","feed")]
    boundary=int(np.quantile(st,.9,method="lower"))
    mask=st<=boundary
    assert mask.sum()==439815 and len(np.unique(su[mask]))==mask.sum()
    assert su.min()>0 and not np.intersect1d(su,user[user>0]).size and st.max()<t0.min()
    assert sz.min()>=2 and sz.max()<=8
    slabel=sup("source","target")
    offset=np.r_[0,np.cumsum(sz)]
    assert np.all(np.add.reduceat(slabel,offset[:-1])==1) and np.all(slabel[offset[:-1]]==1)
    # Raw candidates are identified independently through their within-split embedding index.
    # A repeated/missing index can have multiple matches. The audit checks both the label
    # and the five features at that index to avoid spuriously interchanging such items.
    order=np.sort(np.random.default_rng(321238).choice(np.flatnonzero(mask),96,replace=False))
    files=list(json.loads(SOURCE_MANIFEST.read_text()).values())
    assert len(files)==512 and len(set(files))==len(files)
    names=["item_id__embedding_idx","target","f1","f2","f3","f4","f5"]
    sampled=(pl.scan_parquet(files).select("feed_id","user_id","timestamp",*names)
             .filter(pl.col("feed_id").is_in(pl.Series(sf[order]).implode())).collect())
    lookup={r["feed_id"]:r for r in sampled.iter_rows(named=True)}
    expected_idx=sup("source","cand_idx");numeric=sup("source","base")
    checked=0
    for k in order:
        raw=lookup[sf[k]]
        assert raw["user_id"]==su[k] and raw["timestamp"]==st[k]
        idx=np.asarray(raw[names[0]]);label=np.asarray(raw["target"])
        x=np.array([raw[k] for k in names[2:]],dtype="f2").T
        for z in range(offset[k],offset[k+1]):
            matches=(idx==expected_idx[z])&(label==slabel[z])
            assert matches.any() and np.any(np.all(x[matches]==numeric[z,:5],axis=1))
            checked+=1
    desc=dict(prior_sha256=digest(file), source_file_count=len(files), historical_fit=int(mask.sum()),
              historical_fit_candidate_rows=int(sz[mask].sum()), sample_verified_real_feeds=len(order),
              sample_verified_real_candidate_labels_and_f1_f5=checked, sampled_candidates_positive_first=True,
              source_fit_last=int(st[mask].max()), source_hold_first=int(st[~mask].min()),
              source_known_buyer_overlap_with_any_val=0, old_clean_fit=int(train.sum()),
              calibration_feeds=int(cal[start].sum()), calibration_start=int(threshold),
              calibration_known_buyers=len(np.unique(user[expected_cal&(user>0)])),
              anonymous_calibration_feeds=int((expected_cal&(user<=0)).sum()),
              candidate_rows=len(f),val_feeds=len(start), judge_sha256=digest(OFFICIAL),
              val_feed_sha256=digest(SUP/"val/feed.npy"),val_item_sha256=digest(SUP/"val/item.npy"),
              val_size_sha256=digest(SUP/"val/size.npy"), public=0.3727161009)
    return d,desc


def merge(base,delta,multiplier):
    if multiplier==0: return base
    return (base.astype("f8")+float(multiplier)*delta).astype("f4")


def assess(values,f,i,y,judge=None):
    starts,size=components(f)
    order=np.lexsort((i,y,-values,f))
    pos=np.arange(len(f))-np.repeat(starts,size)+1
    rank=np.empty(len(f),"i4");rank[order]=pos
    weight=1/np.log2(np.arange(size.max())+2)
    dcg=np.add.reduceat(y[order]*weight[pos-1],starts)
    ideal=np.r_[0.,np.cumsum(weight)][np.add.reduceat(y,starts).astype("i4")]
    nd=np.divide(dcg,ideal,where=ideal>0,out=np.ones(len(size)))
    if judge:
        official=judge(pl.DataFrame(dict(feed_id=f,target=y,score=values)))
        assert official["groups"]==len(size) and official["rows"]==len(f)
        np.testing.assert_allclose(official["ndcg"],nd.mean(),atol=1e-12,rtol=0)
    else: official=None
    return dict(ndcg=nd,rank=rank,top=order[starts],summary=official)


def compare(new,ref,y):
    d=new["ndcg"]-ref["ndcg"]
    newrank,oldrank=new["rank"],ref["rank"]
    n1,o1=new["top"],ref["top"]
    pos=y>0
    def n(m):
        return int(np.count_nonzero(m))
    return dict(delta=float(d.mean()),top1_helped=n(y[n1]>y[o1]),top1_hurt=n(y[n1]<y[o1]),
                top1_changed=n(n1!=o1),feeds_helped=n(d>1e-12),feeds_hurt=n(d< -1e-12),
                deep_positives_before=n(pos&(oldrank>30)),deep_rise_any=n(pos&(oldrank>30)&(newrank<oldrank)),
                deep_to_top30=n(pos&(oldrank>30)&(newrank<=30)),top30_to_deep=n(pos&(oldrank<=30)&(newrank>30)),
                deep_to_top10=n(pos&(oldrank>30)&(newrank<=10)),top10_to_deep=n(pos&(oldrank<=10)&(newrank>30)))


def check_training_artifacts():
    import torch

    from ..full_list_sampling.train import Scorer

    torch.set_num_threads(2)
    initial_directory=Path("/tmp/avito-all-shards-transport")
    x=sup("val","base")
    sample=np.sort(np.random.default_rng(73058).choice(len(x),512,replace=False))
    input_rows=torch.from_numpy(x[sample])
    times=sup("source","timestamp")
    source=np.flatnonzero(times<=np.quantile(times,.9,method="lower"))
    result={}
    for seed in SEEDS:
        rng=np.random.default_rng(72033+seed)
        for _ in range(3): rng.permutation(5006)
        raw_plan=rng.permutation(source)
        expected_order=hashlib.sha256(raw_plan.tobytes()).hexdigest()
        receipt=json.loads((HERE/f"training-{seed}.json").read_text())
        init=initial_directory/f"ordinary-{seed}.pt"
        weights=torch.load(init,weights_only=True,map_location="cpu")
        model=Scorer(weights["mean"],weights["deviation"]).eval()
        model.load_state_dict(weights)
        local={}
        with torch.no_grad():
            original=model(input_rows)
            for arm in ARMS:
                record=receipt[arm]
                assert record["steps"]==237 and record["source_order"]==expected_order
                assert sum(record["meta_folds"])==5006
                assert record["sources"]==(0 if arm=="target_only" else len(source))
                checkpoint=WORK/f"{arm}-{seed}.pt"
                model.load_state_dict(torch.load(checkpoint,weights_only=True,map_location="cpu"))
                delta=(model(input_rows)-original).numpy()
                cached=np.load(WORK/f"{arm}-{seed}-val.npy",mmap_mode="r")
                error=float(np.max(np.abs(delta-cached[sample])))
                assert error<2e-5
                local[arm]=dict(checkpoint_sha256=digest(checkpoint),sampled_cpu_delta_max_error=error)
        result[str(seed)]=dict(start_sha256=digest(init),source_order_sha256=expected_order,
                               steps_per_arm=237,checkpoint_checks=local)
    return result


def evaluate():
    d,source=provenance()
    f,i,t,y,b,cal=(d[k] for k in ("f","i","t","y","b","prior"))
    assert b.dtype==np.float32
    source["validation_cpu_replay_512_rows_per_model"]=check_training_artifacts()
    forecasts={};params={}; hashes={}
    for arm in ARMS:
        seeds=[]
        for seed in SEEDS:
            path=WORK/f"{arm}-{seed}-val.npy"; v=np.load(path,mmap_mode="r")
            assert v.shape==f.shape and v.dtype==np.float32 and np.isfinite(v).all()
            hashes[path.name]=digest(path)
            seeds.append(v)
            forecasts[f"{arm}_fixed_seed{seed}"]=merge(b,v,1.)
        diff=(seeds[0].astype("f8")+seeds[1])/2
        calibration_ndcg=[per_feed_ndcg(f[cal],y[cal],merge(b[cal],diff[cal],a))[1].mean() for a in GRID]
        a=GRID[int(np.argmax(calibration_ndcg))]
        forecasts[f"{arm}_fixed"]=merge(b,diff,1.)
        forecasts[f"{arm}_calibrated"]=merge(b,diff,a)
        params[arm]=dict(multiplier=a,calibration_full_ndcg_grid=calibration_ndcg)
    judge=official_scorer()
    waves={}
    for wave,mask in (("early",(t>FIT_END)&(t<=TUNE_END)),("late",t>TUNE_END)):
        ff,ii,yy=f[mask],i[mask],y[mask]
        ref=assess(b[mask],ff,ii,yy,judge)
        count=len(ref["ndcg"])
        assert count=={"early":2069,"late":4811}[wave]
        result={"base":ref["summary"]["ndcg"],"feeds":count,"rows":len(ff),"models":{},"real_vs":{}}
        stats={"base":ref}
        for name,score in forecasts.items():
            x=score[mask]
            # An identical float32 result shares the same already-verified official NDCG.
            if np.array_equal(x,b[mask]):
                metrics=ref
            elif name.endswith("_calibrated") and params[name.removesuffix("_calibrated")]["multiplier"]==1:
                metrics=stats[name.replace("_calibrated","_fixed")]
            else:
                metrics=assess(x,ff,ii,yy,judge)
            result["models"][name]=dict(ndcg=metrics["summary"]["ndcg"],vs_base=compare(metrics,ref,yy))
            stats[name]=metrics
        for stage in ("fixed","calibrated"):
            real=stats["real_"+stage]
            result["real_vs"][stage]={a:compare(real,stats[a+"_"+stage],yy) for a in ARMS[1:]}
        waves[wave]=result
        print(wave, "base",result["base"], "fixed", result["models"]["real_fixed"]["vs_base"]["delta"],
              "calibrated",result["models"]["real_calibrated"]["vs_base"]["delta"], flush=True)
    gate={}
    for stage in ("fixed","calibrated"):
        gate[stage]=all(w["models"]["real_"+stage]["vs_base"]["delta"]>0 and
                        all(x["delta"]>0 for x in w["real_vs"][stage].values()) for w in waves.values())
    result=dict(source=source,prediction_sha256=hashes, fixed_multiplier=1,grid=GRID,
                calibration=params,waves=waves,numerical_pass_both_waves_vs_base_and_controls=gate,
                test_inference_requested=False)
    save("results.json",result)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check-inputs",action="store_true")
    args=parser.parse_args()
    if args.check_inputs:
        _,info=provenance()
        save("evaluation-inputs.json",info)
        print(info,flush=True)
    else:
        evaluate()
