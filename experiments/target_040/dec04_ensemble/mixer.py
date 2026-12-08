"""Choose score mixtures on early, then report official full-val and forward-time NDCG."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
from avito_ranker.metrics import ndcg_per_feed
from scipy.special import ndtri

from .. import validation
from ..fdx_pilot import blend, verify

C=Path(".cache/target040")
HOST=Path("/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026")
OUT=HOST/"dec04_ensemble"
# Files list all candidates in the canonical flat split order. The second model name, where
# present, supplies strictly forward-in-time predictions on the two held waves.
P={
    "content":(C/"dec04_neural/content","oof","temporal"),
    "content_rich":(C/"dec04_neural/content-target","oof","temporal"),
    "graph":(C/"dec04_signal","graphstrict",None),
    "semantic":(C/"dec04_signal","semown",None),
    "e125":(C/"dec04_neural/e125","oof","temporal"),
    "e125_ep2":(C/"dec04_neural/e125-checkpoints","source",None),
    "e125_src":(C/"dec04_neural/e125","source",None),
    "strict_mix":(OUT/"strict-content","oof","temporal"),
    "historic_mix":(OUT/"historical","oof","temporal"),
    "e125_mix":(OUT/"strict-e125","oof","temporal"),
    "bounded_priors":(HOST/"dec04_bounded_features","priors",None),
    "matched_nn":(HOST/"dec04_terminal/scaled/131072/neural","cold-native",None),
    "bounded_rich":(HOST/"dec04_bounded_features","disjoint",None),
    "native_exam":(HOST/"dec04_native/exam-adapted","early",None),
    "native_swa":(HOST/"dec04_native/exam-adapted","swa",None),
    "native_density":(HOST/"dec04_native/panel-density160/covis/exam-adapted","early",None),
    "native_uniform":(HOST/"dec04_native/panel-density160/covis/exam-uniform","early",None),
    "warm_density":(HOST/"dec04_native/warm-production","density",None),
    "warm_uniform":(HOST/"dec04_native/warm-production","uniform",None),
    "small_warm_density":(HOST/"dec04_native/warm-previous20","density",None),
    "external_fdx":(HOST/"dec04_native/warm-external","source",None),
    "full_fdx":(C/"fdx-pilot-all","fdx",None),
    "full_t1":(C/"fdx-pilot-all","baseline",None),
    "full_t2":(C/"fdx-pilot-all","teacher",None),
    "adapted":(HOST/"dec04_adaptation/full-warm","oof","temporal"),
    "stack":(C/"dec04_stack","residual",None),
    "sem_stack":(C/"dec04_signal","semstack",None),
    "old20":(C/"fdx-20pct","fdx",None),
    "external_proxy":(C/"dec04_stack","proxy",None),
    "source_tree":(HOST/"dec04_exposure","corrected",None),
}
SPECIAL={
    "previous_tree":(OUT/"previous-tree","oof-val.npy","temporal-val.npy","test.npy"),
    "previous_slate":(HOST/"dec04_slate/previous20","standalone-oof-val.npy","standalone-temporal-val.npy","standalone-test.npy"),
    "strict_slate":(HOST/"dec04_slate/strict","standalone-oof-val.npy","standalone-temporal-val.npy","standalone-test.npy"),
    "strict_bounded":(OUT/"strict-bounded","oof-val.npy","temporal-val.npy","test.npy"),
    "covis_e125":(HOST/"dec04_bounded_covis/readout","e125-source-oof.npy","e125-source-temporal.npy","e125-source-test.npy"),
    "covis_strict":(HOST/"dec04_bounded_covis/readout","e125-ensemble-oof.npy","e125-ensemble-temporal.npy","e125-ensemble-test.npy"),
    "market_fdx":(HOST/"dec04_catalog/market-readout/full-fdx","rank_interactions-oof-val.npy","rank_interactions-temporal-val.npy","rank_interactions-test.npy"),
    "prior_fdx":(HOST/"dec04_bounded_features/readout","fdx-source-oof.npy","fdx-source-temporal.npy","fdx-source-test.npy"),
    "readout_fdx":(HOST/"dec04_readout/pairwise-newton-trust","standalone-oof-val.npy","standalone-temporal-val.npy","standalone-test.npy"),
    "prior_strict":(HOST/"dec04_bounded_features/readout","content-ensemble-oof.npy","content-ensemble-temporal.npy","content-ensemble-test.npy"),
    "neighbour_strict":(HOST/"dec04_neighbour","content-ensemble-oof.npy","content-ensemble-temporal.npy","content-ensemble-test.npy"),
}
RECIPES={
    "strict-covis":[("covis_e125",),("covis_strict",),("strict_slate",),
                    ("strict_slate","covis_e125"),("strict_slate","covis_strict"),
                    ("covis_e125","covis_strict","strict_slate")],
    "strict-first-native":[("strict_slate",),("strict_bounded",),("native_exam",),("native_swa",),
                           ("strict_slate","native_exam"),("strict_bounded","native_exam"),
                           ("strict_slate","native_swa"),("strict_slate","native_exam","strict_bounded"),
                           ("covis_e125",),("covis_e125","native_exam"),("covis_strict","native_exam","strict_slate")],
    "strict-native-density":[("strict_slate",),("strict_bounded",),("native_density",),("native_exam","native_density"),
                             ("strict_slate","native_density"),("strict_bounded","native_density"),
                             ("strict_slate","native_exam","native_density")],
    "historical-distilled-donors":[("historic_mix",),("external_fdx",),("historic_mix","external_fdx"),
                                   ("stack","adapted","external_fdx")],
    "historical-source-warm":[("historic_mix",),("warm_density",),("warm_uniform",),("historic_mix","warm_density"),
                              ("historic_mix","warm_uniform"),("historic_mix","warm_density","external_proxy")],
    "previous20-source-warm":[("previous_tree",),("previous_slate",),("small_warm_density",),
                              ("previous_tree","small_warm_density"),("previous_tree","previous_slate","small_warm_density")],
    "previous20-fusion":[("previous_tree",),("previous_slate",),("old20","previous_slate"),
                         ("previous_tree","previous_slate"),("previous_tree","strict_slate"),
                         ("previous_tree","previous_slate","strict_bounded")],
    "historical-market":[("historic_mix",),("market_fdx",),("historic_mix","market_fdx"),
                         ("stack","market_fdx","external_proxy"),("historic_mix","previous_slate","market_fdx")],
    "strict-content":[("content_rich",),("content_rich","graph"),("content_rich","semantic"),
                      ("content","graph","semantic")],
    "strict-e125":[("strict_mix",),("e125_ep2",),("e125_ep2","strict_mix"),("e125_ep2","content_rich","graph"),("e125_ep2","prior_strict","neighbour_strict"),("e125",),("strict_mix","e125"),("e125","e125_src"),("e125","content_rich"),
                   ("e125","graph"),("e125","content_rich","graph")],
    "strict-bounded":[("e125_mix",),("strict_mix",),("e125_mix","bounded_priors"),("e125_mix","bounded_rich"),
                      ("strict_mix","bounded_rich"),("e125_mix","matched_nn"),("e125_mix","bounded_rich","matched_nn"),("e125","content_rich","bounded_rich")],
    "historical-bounded":[("historic_mix",),("historic_mix","bounded_rich"),("historic_mix","e125_mix","bounded_rich")],
    "strict-e125-source":[("strict_mix",),("e125_ep2",),("strict_mix","e125_ep2"),("e125_ep2","content_rich","graph"),
                          ("e125_ep2","prior_strict","neighbour_strict"),("e125_ep2","prior_strict","matched_nn")],
    "historical-independent":[("historic_mix",),("prior_fdx","readout_fdx"),("historic_mix","readout_fdx"),
                              ("historic_mix","prior_fdx"),("historic_mix","prior_fdx","readout_fdx"),
                              ("stack","prior_fdx","external_proxy"),("adapted","prior_fdx","readout_fdx")],
    "historical-e125":[("stack",),("stack","adapted","external_proxy"),
                       ("stack","adapted","e125"),("stack","external_proxy","e125"),("adapted","e125"),("historic_mix","e125_ep2"),("stack","adapted","e125_ep2")],
    "historical":[("full_fdx","full_t1","full_t2"),("full_fdx","adapted"),("stack",),
                  ("sem_stack","adapted"),("stack","adapted","external_proxy"),
                  ("sem_stack","full_fdx","content_rich"),("adapted","full_t1","full_t2")],
}


def load(name,split,stage):
    if name in SPECIAL:
        folder,oof,forward,test=SPECIAL[name]
        file=test if split=="test" else forward if stage=="forward" else oof
        return np.load(folder/file,allow_pickle=False)
    folder,regular,temporal=P[name]
    tag=temporal if stage=="forward" and temporal else regular
    file=folder/"test.npy" if split=="test" and name in {"strict_mix","historic_mix","e125_mix"} else folder/f"{tag}-{split}.npy"
    return np.load(file,allow_pickle=False)


def layout(split):
    f=pl.read_parquet(blend.FLAT/split/"feeds.parquet")
    idx=f["cand_off"].to_numpy().astype("i8")
    n=f["M"].to_numpy().astype("i8")
    g=np.repeat(np.arange(len(f),dtype="i4"),n)
    assert np.array_equal(idx,np.cumsum(n)-n)
    return f,idx,n,g


def transformed(v,idx,n,g):
    v=np.asarray(v,dtype="f8")
    if v.shape!=(len(g),) or not np.isfinite(v).all(): raise ValueError("Invalid parent")
    v-= (np.add.reduceat(v,idx)/n)[g]
    z=(v/np.maximum(np.sqrt(np.add.reduceat(v*v,idx)/n)[g],1e-6)).astype("f4")
    rank=blend.midrank(v,g)
    # midrank is one-based. Convert to a normal quantile within the slate.
    quant=ndtri(np.clip((rank-.5)/n[g],.0001,.9999)).astype("f4")
    return z,quant


def weights(count):
    if count==1: return [(1.,)]
    if count==2: return [(1-x,x) for x in (.1,.25,.5,.75,.9)]
    return [(.6,.2,.2),(.8,.1,.1),(.4,.3,.3),(.25,.5,.25),(.25,.25,.5)]


def combine(matrix,names,w,scale):
    result=np.zeros_like(matrix[names[0]][scale])
    for name,p in zip(names,w,strict=True): result+=p*matrix[name][scale]
    return result


def cat(stage, only=None):
    rows=RECIPES[stage]
    return [x for x in rows if not only or set(x).issubset(only)]


def run(stage, *, output=None):
    f,idx,n,g=layout("val")
    recipes=cat(stage)
    names=set(itertools.chain.from_iterable(recipes))
    ts=f["timestamp"].to_numpy()
    early=(ts>validation.FIT_END)&(ts<=validation.TUNE_END)
    late=ts>validation.TUNE_END
    m=early[g]
    labels=np.load(blend.FLAT/"val/cand_target.npy")
    e={j:transformed(load(j,"val","forward")[m],np.cumsum(n[early])-n[early],n[early],
                     np.repeat(np.arange(early.sum()),n[early])) for j in names}
    trials=[]
    for group in recipes:
        for w in weights(len(group)):
            for scale in ((0,) if len(group)==1 else (0,1)):
                s=combine(e,group,w,scale)
                per=ndcg_per_feed(s,labels[m],np.cumsum(n[early])-n[early],n[early])
                trials.append((float(per.mean()),group,w,scale))
    trials.sort(key=lambda t:-t[0])
    _,group,w,scale=trials[0]
    folder=OUT/stage if output is None else output
    folder.mkdir(exist_ok=True,parents=True)
    report=dict(weights=dict(zip(group,w)),transform=("z","probit")[scale],trials=len(trials),early_best=trials[0][0],
                selection="2069 early feeds, with forward predictions where available",temporal={},oof={})
    keys=np.column_stack([f["feed_id"].to_numpy()[g],np.load(blend.FLAT/"val/cand_item_id.npy")])
    labelsframe=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),f,g,keys)
    if not np.array_equal(labels,labelsframe["target"].to_numpy()): raise ValueError("Raw val label order mismatch")
    scorer,report["official_sha256"]=validation.organizer_scorer(C/"baseline.zip")
    for mode in ("temporal","oof"):
        mat={j:transformed(load(j,"val","forward" if mode=="temporal" else "oof"),idx,n,g) for j in group}
        v=combine(mat,group,w,scale)
        per=ndcg_per_feed(v,labels,idx,n)
        masks={"early":early,"late":late}
        if mode=="oof": masks.update(all=np.ones(len(n),bool))
        for name,mask in masks.items():
            cut=labelsframe.select("feed_id","target").with_columns(pl.Series("score",v)).filter(mask[g])
            official=scorer(cut)["ndcg"]
            np.testing.assert_allclose(official,per[mask].mean(),atol=1e-10,rtol=0)
            report[mode][name]=float(official)
        np.save(folder/f"{mode}-val.npy",v)
    tf,ti,tn,tg=layout("test")
    tk=np.column_stack([tf["feed_id"].to_numpy()[tg],np.load(blend.FLAT/"test/cand_item_id.npy")])
    mat={j:transformed(load(j,"test","oof"),ti,tn,tg) for j in group}
    test=combine(mat,group,w,scale)
    np.save(folder/"test.npy",test)
    file=folder/"submission.parquet"
    blend.serialize_submission(file,test,tk,blend.TEMPLATE)
    with file.open('rb') as stream: report["sha256"]=hashlib.file_digest(stream,'sha256').hexdigest()
    report.update(file=str(file),test_rows=len(tg),test_feeds=len(tf))
    (folder/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stages",nargs="+",choices=RECIPES)
    for stage in p.parse_args().stages: run(stage)
