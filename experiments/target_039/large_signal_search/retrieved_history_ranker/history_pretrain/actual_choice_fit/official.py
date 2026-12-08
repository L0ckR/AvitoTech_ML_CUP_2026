"""Choose a category-preserving dose on clean calibration and compare on the two official waves."""
import json

import numpy as np
import polars as pl
import torch

from . import data, fit
from .. import evaluate as prior
from ... import evaluate as ev, seed_pool, train
from ...grouped_adaptation import run
from ...transfer_audit import chronological
from ...v9_stream.complement16 import against_swa
from ...weight_average import after_fullft, evaluate as average, forecast


GRID = (0.,1/32,1/16,1/8,1/4,1/2,1.)


def permuted(base, signal, off, feed, item, cat, weight):
    if weight==0:
        return base
    mix = prior.mixing(base, signal, off, weight)
    old = np.lexsort((item,-base,cat,feed))
    new = np.lexsort((item,-base,-mix,cat,feed))
    if not np.array_equal(feed[old],feed[new]) or not np.array_equal(cat[old],cat[new]):
        raise ValueError("A candidate would displace another category")
    scores = np.empty_like(base)
    scores[new] = base[old]
    return scores


def categories(keys):
    frames = []
    for p in train.parts("val"):
        s = train.Shard("val",p)
        frames.append(pl.DataFrame(dict(feed_id=np.repeat(s.feed,s.size),item_id=s.iid,category=s.cat)))
    merged = pl.concat(frames).sort(ev.KEY)
    if not merged.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError("Different categories or candidate keys")
    return merged["category"].to_numpy()


def collect_pairs(d):
    feed_ids=d["f"][d["off"][:-1]]
    bank=train.vectors("val")
    found={w:[[],[],[]] for w in ("early","late")}
    for part in train.parts("val"):
        s=train.Shard("val",part)
        ids=np.searchsorted(feed_ids,s.feed)
        np.testing.assert_array_equal(feed_ids[ids],s.feed)
        for j in np.flatnonzero(d["early"][ids]|d["late"][ids]):
            fi=ids[j]
            pairs=data.pairs(s,j,bank)
            if not len(pairs):
                continue
            lo,hi=d["off"][fi:fi+2]
            items=s.iid[pairs]
            r=np.searchsorted(d["i"][lo:hi],items)+lo
            np.testing.assert_array_equal(items,d["i"][r])
            if not (d["y"][r[:,0]]==1).all() or not (d["y"][r[:,1]]==0).all():
                raise ValueError("Positive and negative candidates are misaligned")
            out=found["early" if d["early"][fi] else "late"]
            for index,column in enumerate((r[:,0],r[:,1],np.full(len(r),fi))):
                out[index].append(column)
    return {w:tuple(np.concatenate(a) for a in parts) for w,parts in found.items()}


def forecasts(keys,d):
    groups=np.select([d[k] for k in ("cal","early","late")],[1,2,3],default=0)
    cols,origins={},{}
    for name in ("real","shuffled"):
        ckpt=data.WORK/f"{name}.pt"
        card=json.loads((data.HERE/f"{name}.json").read_text())
        if ev.sha(ckpt)!=card["sha"] or card["protocol_sha"]!=ev.sha(data.HERE/"protocol.md"):
            raise ValueError("Wrong FE choice weights")
        path=data.WORK/f"val-{name}.parquet"
        note=json.loads(path.with_suffix(".json").read_text()) if path.with_suffix(".json").exists() else {}
        if not path.exists() or note.get("sha")!=ev.sha(path) or note.get("weights_sha")!=card["sha"]:
            model=fit.pretrained().eval()
            model.load_state_dict(torch.load(ckpt,weights_only=True,map_location="cpu"),strict=True)
            scores=prior.predict(model,"val",keys,groups)
            run.save_scores(scores.select(*ev.KEY,pl.col("actual").alias("score")),path)
            ev.write_report(path.with_suffix(".json"),dict(sha=ev.sha(path),weights_sha=card["sha"]))
        cols[name]=ev.keyed_scores(path,keys)
        origins[name]=ev.sha(path)
    return cols,origins


def main():
    keys,off=seed_pool.canonical("val")
    card, incumbent=against_swa.issued()
    with np.load(ev.DATA) as archive:
        d=dict(archive)
    cat=categories(keys)
    logits,origins=forecasts(keys,d)
    raw=after_fullft.read_forecasts(forecast.forecast_path("val",512),keys,card["validation_sha"])
    neural=average.raw_model(raw,"mean","pool",off)
    judge=ev.official_scorer()
    kc,yc,oc,parents=chronological.calibration_data()
    cal=np.repeat(d["cal"],np.diff(off))
    if not keys.filter(pl.Series(cal)).cast(kc.schema).equals(kc):
        raise ValueError("Wrong clean calibration roster")
    parent=after_fullft.half(parents["chronological_refit"],neural[cal],oc)
    f,i=d["f"][cal],d["i"][cal]
    curve=[]
    for w in GRID:
        scores=permuted(parent,logits["real"][cal],oc,f,i,cat[cal],w)
        curve.append(ev.assess(scores,f,i,yc,judge)["summary"]["ndcg"])
    np.testing.assert_allclose(curve[0],.3744081237623924,rtol=0,atol=1e-12)
    weight=GRID[int(np.argmax(curve))]
    selection=dict(weight=weight,grid=GRID,ndcg=curve,source_weights=origins,
                   clean_calibration_sha=ev.sha(chronological.SCORES),cal_feeds=len(oc)-1)
    ev.write_report(data.HERE/"calibration.json",selection)
    parent=ev.parent_validation(d,json.loads((ev.kernel.HERE/"submission.json").read_text()))
    base=after_fullft.half(parent,neural,off)
    pri_path=data.history.WORK/"val.parquet"
    if ev.sha(pri_path)!=json.loads((data.history.HERE/"selection.json").read_text())["feature_sha"]:
        raise ValueError("Pretrained scores changed")
    pri=pl.read_parquet(pri_path)
    if not pri.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError("Pretrained baseline coverage differs")
    pairs=collect_pairs(d)
    previous=json.loads((data.history.HERE/"actual-choices.json").read_text())["waves"]
    waves={}
    for w,(pos,neg,feed) in pairs.items():
        _,ctx=np.unique(feed,return_inverse=True)
        accuracies={}
        for name,x in [("swa512",base),("pretrained",pri["actual"].to_numpy()),*logits.items()]:
            accuracies[name]=fit.accuracy((x[pos]>x[neg])+.5*(x[pos]==x[neg]),ctx)
        for name in ("swa512","pretrained"):
            np.testing.assert_allclose(accuracies[name]["pair_macro"],previous[w]["all"]["macro_pair_accuracy"][name],atol=1e-12,rtol=0)
        mask=np.repeat(d[w],np.diff(off))
        f,i,y=(d[k][mask] for k in ("f","i","y"))
        ow=np.r_[0,np.cumsum(np.diff(off)[d[w]])]
        ref=ev.assess(base[mask],f,i,y,judge)
        np.testing.assert_allclose(ref["summary"]["ndcg"],card["waves"][w]["ndcg"]["mean"],rtol=0,atol=1e-12)
        result={}
        for label,dose in (("selected",weight),("fixed_1_16",1/16)):
            evaluated={name:ev.assess(permuted(base[mask],x[mask],ow,f,i,cat[mask],dose),f,i,y,judge) for name,x in logits.items()}
            real,sham=evaluated["real"],evaluated["shuffled"]
            result[label]=dict(dose=dose,ndcg=real["summary"]["ndcg"],shuffled_ndcg=sham["summary"]["ndcg"],
                 vs_swa=prior.paired(real,ref,y),vs_shuffled=prior.paired(real,sham,y))
        waves[w]=dict(feed_count=int(d[w].sum()),matched_pair_accuracy=accuracies,swa512=ref["summary"]["ndcg"],**result)
    passed=all(v["selected"][c]["delta"]>0 for v in waves.values() for c in ("vs_swa","vs_shuffled"))
    report=dict(waves=waves,real_gain_both=passed,selected_weight=weight,
                source=json.loads((data.HERE/"source.json").read_text())["accuracy"],
                swa512_test_sha=ev.sha(incumbent),pretrained_scores_sha=ev.sha(pri_path),
                calibration_sha=ev.sha(data.HERE/"calibration.json"),public=None)
    ev.write_report(data.HERE/"official.json",report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    main()
