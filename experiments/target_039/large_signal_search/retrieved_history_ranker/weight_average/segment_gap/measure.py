"""Reproduce matching public G3 train-only cohort means and audit our chronological model deltas."""
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from ....sequential_transducer.stage import inventory
from ... import evaluate as ev, seed_pool, train
from ...collab_input import continue_graph as graph
from .. import after_fullft as ref, collect, evaluate as study
from ..issued512_compare.compare import current
from . import counts

HERE = Path(__file__).resolve().parent
LEVELS = ("M","npos [L]","H","user","n_cat","hist_dom (hist_top_cat_share)","feed_dom (max_cat_share)",
          "pos cat novelty [L]","pos f3 cat rank [L]","cold_share_luo","pos coldness luo [L]",
          "pos popularity luo (max) [L]","pos train impressions (max) [L]","hour","day")


def labels(data, doc):
    rawpaths = list(inventory("val").values())
    raw = pl.read_parquet(rawpaths, columns=["feed_id","timestamp","user_id","category_id","target",
                                             "f3","history__category_id","history__item_id"]).sort("feed_id")
    full_history = raw["history__item_id"].list.len().fill_null(0).to_numpy()
    raw_history_categories = raw["history__category_id"].list.len().fill_null(0).to_numpy()
    np.testing.assert_array_equal(full_history,raw_history_categories)
    ids = raw["feed_id"].to_numpy()
    size = np.diff(data["off"])
    pos = np.add.reduceat(data["y"].astype(np.int32),data["off"][:-1])
    ts = raw["timestamp"].to_numpy().astype("i8")
    np.testing.assert_array_equal(ids,data["f"][data["off"][:-1]])
    np.testing.assert_array_equal(ts,data["t"][data["off"][:-1]])
    np.testing.assert_array_equal(raw["target"].list.len().to_numpy(),size)
    np.testing.assert_array_equal(raw["target"].list.sum().to_numpy(),pos)
    count = pl.read_parquet(counts.OUTPUT)
    if ev.sha(counts.OUTPUT)!=doc["output_sha"] or not count["feed_id"].equals(raw["feed_id"]):
        raise ValueError("Different diagnostic count coordinates")
    def col(k):
        return count[k].to_numpy()
    nc, concentration, hdom, novel, f3rank = [], [], [], [], []
    for c, y, f3, history in raw.select("category_id","target","f3","history__category_id").iter_rows():
        c, y, f3, history = np.asarray(c), np.asarray(y)>0, np.asarray(f3), np.asarray(history or [])
        cats,ix,n = np.unique(c,return_index=True,return_counts=True)
        nc.append(len(n)); concentration.append(n.max()/len(c))
        hdom.append(np.unique(history,return_counts=True)[1].max(initial=0)/max(len(history),1))
        target_categories = np.unique(c[y])
        history_hits = np.flatnonzero(np.isin(history,target_categories))
        novel.append(history_hits[0] if len(history_hits) else 1_000_000)
        best = f3[ix][np.isin(cats,target_categories)].max()
        f3rank.append((f3[ix] > best).sum())
    nc, concentration, hdom, novel, f3rank = map(np.asarray,(nc,concentration,hdom,novel,f3rank))
    uid, tr = raw["user_id"].to_numpy(), col("train_feeds")
    cold, cp = col("cold_items")/size,col("cold_positives")
    hour = ((ts+10800)//3600)%24
    freq = lambda v: np.select([v==0,v<=10,v<=100,v<=1000],["0","1-10","11-100","101-1000"],">1000")
    bins = {
        "M": np.select([size<=10,size<=25,size<=50,size<=100,size<=200],["005-10","011-25","026-50","051-100","101-200"],"201-300"),
        "H": np.select([full_history==0,full_history<20,full_history<64,full_history<192,full_history<256],["0","1-19","20-63","64-191","192-255"],"256"),
        "npos [L]": np.select([pos==1,pos==2,pos<=5],["1","2","3-5"],"6+"),
        "user": np.select([uid==0,tr==0,tr==1,tr<=4],["uid0","tr0","tr1","tr2-4"],"tr5+"),
        "hour": np.select([hour<6,hour<10,hour<14,hour<18],["h00-05","h06-09","h10-13","h14-17"],"h18-23"),
        "day": np.where((ts+10800)//86400<20720,"Tue","Thu"),
        "n_cat": np.select([nc<=4,nc<=8,nc<=12,nc<=18],["01-4","05-8","09-12","13-18"],"19+"),
        "feed_dom (max_cat_share)": np.select([concentration<.15,concentration<.3,concentration<.5],
                                               ["<15%","15-30%","30-50%"],">=50%"),
        "hist_dom (hist_top_cat_share)": np.select([full_history==0,hdom<.25,hdom<.5,hdom<.75],
                                                   ["H0","<25%","25-50%","50-75%"],">=75%"),
        "pos cat novelty [L]": np.select([novel<8,novel<32,novel<1000000],["last8","h8-31","h>=32"],"never"),
        "pos f3 cat rank [L]": np.select([f3rank==0,f3rank==1,f3rank==2,f3rank<=5],["#1","#2","#3","#4-6"],"#7+"),
        "cold_share_luo": np.select([cold<.15,cold<.3,cold<.45],["<15%","15-30%","30-45%"],">=45%"),
        "pos coldness luo [L]": np.select([cp==pos,cp==0],["all-cold","all-warm"],"mixed"),
        "pos popularity luo (max) [L]": freq(col("highest_positive_history_count")),
        "pos train impressions (max) [L]": freq(col("highest_positive_train_impressions")),
    }
    return bins, col("later_snapshot"), size, pos, full_history


def mask_proof():
    torch.set_num_threads(1)
    bank = train.get_bank("val","mmap","cpu")
    checked = []
    for part in (0,17,63):
        sh,block,lut=train.prepare("val",part,bank,"cpu")
        original=pl.read_parquet(inventory("val")[part],columns=["feed_id","history__item_id"])
        official=dict(zip(original["feed_id"],original["history__item_id"].list.len().fill_null(0),strict=True))
        indices=np.unique([sh.hlen.argmin(),np.argmin(np.abs(sh.hlen.astype(np.int32)-190)),sh.hlen.argmax()])
        batch=graph.converter_for(sh)(block,indices,lut)
        expected=np.array([official[int(sh.feed[j])] for j in indices])
        np.testing.assert_array_equal(batch.history_mask.sum(1).numpy(),expected)
        np.testing.assert_array_equal(batch.history_length.numpy(),expected)
        checked += [{"part":part,"feed":int(sh.feed[j]),"history_tokens_at_model_input":int(v)} for j,v in zip(indices,expected,strict=True)]
    if not any(r["history_tokens_at_model_input"]==256 for r in checked):
        raise ValueError("No full 256-event model input was tested")
    return checked


def get_scores(data):
    audit, anchor = current()
    keys, off = seed_pool.canonical("val")
    np.testing.assert_array_equal(keys.to_numpy(),np.column_stack((data["f"],data["i"])))
    np.testing.assert_array_equal(off,data["off"])
    frames = {}
    scores = {}; receipts={}
    for step in (200,384,512):
        receipt=json.loads((collect.HERE/f"standalone-{step}.json").read_text())
        frame=ref.read_forecasts(collect.WORK/f"{step}-val.parquet",keys,receipt["raw_sha"])
        receipts[step]=receipt["raw_sha"]
        for state in (("last","mean") if step!=384 else ("mean",)):
            name=state+str(step)
            raw=study.raw_model(frame,state,"pool",off)
            value=ev.assess(raw,data["f"],data["i"],data["y"],ev.official_scorer())
            np.testing.assert_allclose(value["ndcg"].mean(),receipt["ndcg"][state+"pool"],atol=1e-12,rtol=0)
            scores[name]=value["ndcg"]; frames[name]=raw
        if step==512 and receipt["raw_sha"]!=audit["files_sha256"]["val"]:
            raise ValueError("Different issued SWA model source")
    base=ev.parent_validation(data,json.loads((ev.kernel.HERE/"submission.json").read_text()))
    ft,ext,take,_=ref.fullft_external(keys,data,base)
    candidates={"issued_swa512":ref.half(base,frames["mean512"],off)[take],
                "issued_graph200":ref.half(base,frames["last200"],off)[take],
                "public_kernel":base[take],"issued_FT200":ft}
    nd={}; tops={}
    for k,v in candidates.items():
        a=ev.assess(v,data["f"][take],data["i"][take],data["y"][take],ev.official_scorer())
        nd[k]=np.full(len(ext),np.nan); nd[k][ext]=a["ndcg"]
        tops[k]=np.full(len(ext),-1); tops[k][ext]=data["y"][take][a["top"]]
    for wave in ("early","late"):
        np.testing.assert_allclose(nd["issued_swa512"][data[wave]].mean(),anchor["waves"][wave]["candidate"],rtol=0,atol=1e-12)
    return scores,nd,tops,receipts


def main():
    if ev.sha(ev.DATA)!=ev.DATA_SHA:
        raise ValueError("Validation records have changed")
    with np.load(ev.DATA) as archive:
        data=dict(archive)
    ev.validate_groups(data)
    bins,excluded,size,pos,hlen=labels(data,json.loads((counts.HERE/"count-inputs.json").read_text()))
    trainonly,nd,tops,receipts=get_scores(data)
    own=trainonly["mean512"]
    author=pl.read_csv(HERE/"segments_G3.csv")
    author_rows={(r["seg"],r["bucket"]):r for r in author.iter_rows(named=True)}
    family=pl.read_csv(HERE/"a1_family_table.csv")
    g3=float(family.filter(pl.col("fam")=="POOL_G3")["pool_to"].item())
    n=len(size); keep=~excluded
    if (n,int(keep.sum()),int(excluded.sum()))!=(14423,14306,117):
        raise ValueError("Validation cohort size changed")
    disc=np.r_[0.,np.cumsum(1/np.log2(np.arange(size.max())+2))]
    random=disc[size]*pos/(size*disc[pos])
    allrows={}; match={}; chronological={}
    for name in LEVELS:
        vs={}
        for bucket in np.unique(bins[name]):
            in_bin=bins[name]==bucket; sel=in_bin&keep
            if (name,bucket) not in author_rows and sel.sum()<30:
                continue
            row=author_rows[(name,bucket)]
            if row["n"]!=int(sel.sum()):
                raise ValueError(f"Cohort count mismatch: {name}, {bucket}, ours={sel.sum()}, author={row['n']}")
            author_nd=float(row["G3"]-row["FThalf G3-G3to"]); our_nd=float(own[sel].mean())
            vs[str(bucket)]=dict(feeds=int(sel.sum()),G3_TO=author_nd,SWA512=our_nd,gap=author_nd-our_nd,
                contribution_to_all_14423=(author_nd-our_nd)*int(sel.sum())/n,
                contribution_to_14306=(author_nd-our_nd)*int(sel.sum())/keep.sum())
        if sum(v["feeds"] for v in vs.values())!=int(keep.sum()):
            raise ValueError(f"Uncovered author cohorts in {name}")
        match[name]=vs
    g3kept=sum(r["G3_TO"]*r["feeds"] for r in match["M"].values())/keep.sum()
    keptgap=g3kept-own[keep].mean()
    for name in LEVELS:
        np.testing.assert_allclose(sum(r["contribution_to_14306"] for r in match[name].values()),keptgap,atol=2e-15,rtol=0)
    for name in ("M","npos [L]","H","pos coldness luo [L]","pos cat novelty [L]","pos f3 cat rank [L]"):
        groups={"all":np.ones(n,bool),**{str(b):bins[name]==b for b in np.unique(bins[name])}}
        allrows[name]={}; chronological[name]={}
        for key,m in groups.items():
            a={k:float(v[m].mean()) for k,v in trainonly.items()}
            allrows[name][key]=dict(feeds=int(m.sum()), candidates=int(size[m].sum()), positives=int(pos[m].sum()),
                raw_full_ndcg=a,uniform_random_expected=float(random[m].mean()),
                mean512_minus_mean384=a["mean512"]-a["mean384"],mean512_minus_last200=a["mean512"]-a["last200"])
            chronological[name][key]={}
            for w in ("early","late"):
                s=m&data[w]; metrics={k:float(v[s].mean()) for k,v in nd.items()}
                other={k:dict(delta=metrics["issued_swa512"]-v,
                              top1_helped=int(np.sum(tops["issued_swa512"][s]>tops[k][s])),
                              top1_hurt=int(np.sum(tops["issued_swa512"][s]<tops[k][s])))
                       for k,v in metrics.items() if k!="issued_swa512"}
                chronological[name][key][w]=dict(feeds=int(s.sum()),scores=metrics,issued_swa512_vs=other,
                    train_only_512=float(own[s].mean()),train_only_512_minus_last200=float((own-trainonly["last200"])[s].mean()),
                    train_only_512_minus_public_kernel=float((own[s]-nd["public_kernel"][s]).mean()))
    cross={}
    for m in np.unique(bins["M"]):
        line={}
        for p in np.unique(bins["npos [L]"]):
            s=(bins["M"]==m)&(bins["npos [L]"]==p)
            if s.any():
                line[str(p)]=dict(feeds=int(s.sum()),ndcg=float(own[s].mean()),uniform_random_expected=float(random[s].mean()),
                    mean512_minus_last200=float((own-trainonly["last200"])[s].mean()))
        cross[str(m)]=line
    frame=pl.DataFrame(dict(feed_id=data["f"][data["off"][:-1]],M=size,K=pos,H=hlen,
        excluded_later_snapshot=excluded,early=data["early"],late=data["late"],**trainonly,
        **{k:pl.Series(v,nan_to_null=True) for k,v in nd.items()}))
    if frame.height!=n:
        raise ValueError("Invalid per-feed archive")
    frame.write_parquet(HERE/"per-feed.parquet")
    docs=dict(official_inputs_sha=ev.DATA_SHA, archives=receipts, author_segments_sha=ev.sha(HERE/"segments_G3.csv"),
              author_full_sha=ev.sha(HERE/"a1_family_table.csv"), per_feed_evidence_sha=ev.sha(HERE/"per-feed.parquet"),
              identical_counts_and_complete_partitions=list(LEVELS), model_history_input_smoke=mask_proof(),
              all_14423=dict(feeds=n, rows=int(size.sum()),G3_TO=g3,SWA512=float(own.mean()),gap=float(g3-own.mean())),
              matched_14306=dict(feeds=int(keep.sum()),G3_TO=float(g3kept),SWA512=float(own[keep].mean()),gap=float(keptgap)),
              omitted_117=dict(feeds=int(excluded.sum()),SWA512=float(own[excluded].mean()),
                 G3_TO_inferred=float((g3*n-g3kept*keep.sum())/excluded.sum()),
                 contribution_to_full_gap_by_remainder=float(g3-own.mean()-keptgap*keep.sum()/n)),
              history_full_gt128=dict(feeds=int((hlen>128).sum()),share=float((hlen>128).mean()),
                  full256_feeds=int((hlen==256).sum()),max_history=int(hlen.max())),
              matching_author_partitions=match,all_feed_partitions=allrows,
              all_M_by_npos=cross,protected_chronological=chronological)
    ev.write_report(HERE/"comparison.json",docs)
    print(json.dumps({k:docs[k] for k in ("all_14423","matched_14306","omitted_117","history_full_gt128")}),flush=True)


if __name__=="__main__":
    main()
