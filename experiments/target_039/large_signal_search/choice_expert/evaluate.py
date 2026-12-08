"""Evaluate selection, harm and full NDCG of production-trained choice scores."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.stats import rankdata

from experiments.neural_fulltrain_20261117.compare import digest, ordinal, per_feed_ndcg
from experiments.target_039.learner.fit import FIT_END, OOF, R02, SEEDS, TUNE_END
from experiments.target_039.position_permutation.mid_refit.evaluate import reference
from experiments.target_039.position_permutation.refit.evaluate import official_scorer

HERE = Path(__file__).resolve().parent
RAW = Path("/tmp/avito-model-plan/real_val/impressions")
DEFAULT = Path("/tmp/avito-choice-expert/validation-predictions.parquet")
KEYS = ["feed_id","item_id","target"]
SOURCE = ["direct","intrinsic","donor"]
BINS = HERE.parent / "source_audit/lengths.json"


def components(feed):
    starts=np.r_[0,np.flatnonzero(np.diff(feed))+1]
    sizes=np.diff(np.r_[starts,len(feed)])
    return starts,sizes


def centered(values,starts,sizes):
    return values - np.repeat(np.add.reduceat(values,starts)/sizes,sizes)


def calibration(anchor,raw,labels,feed,fit,starts,sizes):
    source=centered(raw.astype(float),starts,sizes)
    scale=source[fit].std().clip(.0001)
    source=source/scale
    x=np.column_stack((anchor[fit],source[fit]))
    st,sz=components(feed[fit])
    y=labels[fit].astype(float)
    y=y/np.repeat(np.add.reduceat(y,st),sz)
    def loss(w):
        z=x@w
        exp=np.exp(z-np.repeat(np.maximum.reduceat(z,st),sz))
        p=exp/np.repeat(np.add.reduceat(exp,st),sz)
        return -y@np.log(p.clip(1e-100))/len(st)+.005*w[1]**2, x.T@(p-y)/len(st)+[0.,.01*w[1]]
    result=minimize(loss,[1.,0.],jac=True,method="L-BFGS-B",bounds=[(.05,8.),(-8.,8.)])
    assert result.success and np.isfinite(result.x).all()
    return (result.x[0]*anchor+result.x[1]*source).astype(np.float32),dict(base=result.x[0],expert=result.x[1],scale=scale)


def prepare():
    raw=pl.read_parquet(str(RAW/"*.parquet"),columns=["feed_id","item_id","target","timestamp","user_id"]).explode("item_id","target").sort("feed_id","item_id")
    feeds,items,labels,times,users=(raw[n].to_numpy() for n in ("feed_id","item_id","target","timestamp","user_id"))
    before=times<=FIT_END
    fit=before & ~((users!=0) & np.isin(users,np.unique(users[~before & (users>0)])))
    assert np.unique(feeds[fit]).size==7533
    held, _, _, incumbent, _, _, _=reference()
    assert raw.filter(~before).select(KEYS).cast(held.select(KEYS).schema).equals(held.select(KEYS))
    old=[]; later=[]
    for seed in SEEDS:
        for file,mask,dest in ((OOF/f"oof_nn_seed-{seed}.parquet",before,old),(R02/f"seed-{seed}/validation_predictions.parquet",~before,later)):
            other=pl.read_parquet(file).sort("feed_id","item_id")
            keys=raw.filter(mask).select(KEYS)
            assert keys.equals(other.select(KEYS).cast(keys.schema))
            dest.append(other["score"].to_numpy().astype(float))
    oldrank=ordinal(feeds[before],items[before],np.mean([ordinal(feeds[before],items[before],x) for x in old],axis=0))
    ranks=np.empty(len(raw),np.float32)
    ranks[before]=oldrank
    ranks[~before]=incumbent
    raw_logits=np.empty(len(raw),float)
    raw_logits[before]=np.mean(old,axis=0)
    raw_logits[~before]=np.mean(later,axis=0)
    st,sz=components(feeds)
    order=np.lexsort((ranks,feeds))
    sorted_logits=np.lexsort((raw_logits,feeds))
    anchor=np.empty(len(raw),float)
    # Minimum epsilon to preserve only extremely rare ties in the logit distribution.
    v=raw_logits[sorted_logits].copy()
    v+=1e-10*(np.arange(len(raw))-np.repeat(st,sz))
    anchor[order]=v
    assert np.array_equal(ordinal(feeds,items,anchor),ranks)
    return raw,fit,ranks,centered(anchor,st,sz)


def ranked_metrics(scores,f,i,y):
    value=scores.astype(np.float32)
    order=np.lexsort((i,y,-value,f))
    st,sz=components(f)
    top=order[st]
    ids,nd=per_feed_ndcg(f,y,value)
    assert np.array_equal(ids,f[st])
    return nd,top


def diagnostics(scores,keep,start,sizes,y):
    rates=[]
    for st,n in zip(start,sizes):
        sl=slice(st,st+n)
        mask=keep[sl]
        lab=y[sl][mask]
        pos=int(lab.sum())
        neg=int(len(lab)-pos)
        if pos and neg:
            ranks=rankdata(scores[sl][mask],method="average")
            rates.append((ranks[lab>0].sum()-pos*(pos+1)/2)/(pos*neg))
    return {"feeds":len(rates),"pair_accuracy":float(np.mean(rates))}


def transfer(delta,sizes,bins):
    result=0.
    for row in bins:
        sel=(sizes>=row["lo"]) & (sizes<=row["hi"])
        if row["public_weight"]==0:
            continue
        assert sel.any()
        result+=float(delta[sel].mean())*row["public_weight"]
    return result


def run(path,output):
    raw,fit,ranks,anchor=prepare()
    pred=pl.read_parquet(path)
    if not pred.select(KEYS).cast(raw.select(KEYS).schema).equals(raw.select(KEYS)):
        raise ValueError("Expert input must contain all 14,423 sorted validation feeds and original labels")
    f,i,y,t=(raw[n].to_numpy() for n in ("feed_id","item_id","target","timestamp"))
    v={n:pred[n].to_numpy().astype(np.float64) for n in SOURCE}
    assert all(np.isfinite(a).all() for a in v.values())
    st,sz=components(f)
    before=t<=FIT_END
    signals=dict(v,personal_vs_donor=v["direct"]-v["donor"],personal_vs_intrinsic=v["direct"]-v["intrinsic"])
    scores={"incumbent":ranks, **v}
    weights={}
    for name,signal in signals.items():
        scores["add_"+name],weights[name]=calibration(anchor,signal,y,f,fit,st,sz)
    bins=json.loads(BINS.read_text())["bins"]
    if len(bins)==16 and bins[-1]["hi"]==350:
        # The fixed 17th interval is empty in both the raw Public and validation rosters.
        assert sum(b["public"] for b in bins)==8580 and sz.max()<351
        bins.append({"lo":351,"hi":99999,"public_weight":0.})
    assert len(bins)==17 and abs(sum(k["public_weight"] for k in bins)-1)<1e-12
    official=official_scorer()
    result={}
    standard_contrasts={"direct_minus_donor":("direct","donor"), "direct_minus_intrinsic":("direct","intrinsic"),
                        "add_direct_minus_add_donor":("add_direct","add_donor"),
                        "add_direct_minus_add_intrinsic":("add_direct","add_intrinsic")}
    for name,mask in (("early",(t>FIT_END)&(t<=TUNE_END)),("late",t>TUNE_END),("pooled",~before)):
        fs,it,ys=f[mask],i[mask],y[mask]
        starts,sizes=components(fs)
        nd,top={},{}
        for arm,score in scores.items():
            nd[arm],top[arm]=ranked_metrics(score[mask],fs,it,ys)
            if name!="pooled":
                off=official(pl.DataFrame({"feed_id":fs,"target":ys,"score":score[mask].astype(np.float32)}))
                np.testing.assert_allclose(nd[arm].mean(),off["ndcg"],atol=1e-12,rtol=0)
        def difference(a,b):
            delta=nd[a]-nd[b]
            return {"delta_ndcg":float(delta.mean()),"delta_public_length_mix":transfer(delta,sizes,bins),
                    "positive_to_top1":int(((ys[top[a]]>0)&(ys[top[b]]==0)).sum()),
                    "positive_lost_top1":int(((ys[top[a]]==0)&(ys[top[b]]>0)).sum()),
                    "top1_item_changed":int((it[top[a]]!=it[top[b]]).sum()),
                    "feeds_gain":int((delta>1e-12).sum()),"feeds_loss":int((delta< -1e-12).sum())}
        arms={}
        for a in scores:
            arms[a]={"ndcg":float(nd[a].mean()),"top1_positives":int(ys[top[a]].sum()),
                     "ndcg_public_length_mix":transfer(nd[a],sizes,bins)}
            if a!="incumbent":
                arms[a].update(difference(a,"incumbent"))
        keep=ranks[mask]>np.repeat(sizes,sizes)-10
        pair={a:diagnostics(v[mask],keep,starts,sizes,ys) for a,v in scores.items() if a in ["incumbent",*SOURCE]}
        result[name]={"n_feeds":len(starts),"n_rows":len(fs),"metrics":arms,"contrasts":{k:difference(a,b) for k,(a,b) in standard_contrasts.items()},
                      "pair_choice_in_incumbent_top10":pair}
    report={"input":str(path),"input_sha256":digest(path),"evaluator_sha256":digest(Path(__file__)),
            "protocol_sha256":digest(HERE/"evaluation-protocol.md"),"public_bins_sha256":digest(BINS),
            "fit_feeds":len(np.unique(f[fit])),"fit_rows":int(fit.sum()),"weights":weights,"waves":result}
    temp=output.with_suffix(".partial")
    temp.write_text(json.dumps(report,indent=2)+"\n")
    temp.replace(output)
    for wave in ("early","late"):
        print(wave,result[wave]["metrics"]["add_direct"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--predictions",type=Path,default=DEFAULT)
    parser.add_argument("--output",type=Path,default=HERE/"results.json")
    args=parser.parse_args()
    run(args.predictions,args.output)
