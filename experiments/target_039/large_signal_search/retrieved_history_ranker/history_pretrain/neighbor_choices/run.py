"""Limit a supervised preference score to disjoint pairs of mutually nearest listed items."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from ..actual_choice_fit import data, fit, official
from .. import evaluate as history
from ... import evaluate as ev, seed_pool, train
from ...grouped_adaptation.swa_source import profiles
from ...transfer_audit.chronological import calibration_data
from ...v9_stream.complement16 import against_swa
from ...weight_average import after_fullft, evaluate as averages


HERE = Path(__file__).resolve().parent
GRID = (0., .125, .25, .5, 1.)


def pair_indices(split, keys, off):
    bank=train.vectors(split)
    items, feeds=(keys[k].to_numpy() for k in ("item_id","feed_id"))
    first=feeds[off[:-1]]
    pairs=[]
    for part in train.parts(split):
        shard=train.Shard(split,part)
        locations=np.searchsorted(first,shard.feed)
        np.testing.assert_array_equal(first[locations],shard.feed)
        for j, loc in enumerate(locations):
            lo,hi=shard.offset[j:j+2]
            order=np.argsort(shard.iid[lo:hi])
            np.testing.assert_array_equal(shard.iid[lo:hi][order],items[off[loc]:off[loc+1]])
            idx=shard.idx[lo:hi][order]
            rows=np.flatnonzero(idx>=0)
            vectors=bank[idx[rows]].astype("f4")
            norms=np.linalg.norm(vectors,axis=1)
            ok=norms>0
            rows=rows[ok]
            if len(rows)<2:
                continue
            vectors=vectors[ok]/norms[ok,None]
            cosine=vectors@vectors.T
            cat=shard.cat[lo:hi][order][rows]
            legal=cat[:,None]==cat[None,:]
            np.fill_diagonal(legal,False)
            cosine[~legal]=-np.inf
            closest=cosine.argmax(1)
            indices=np.arange(len(rows))
            take=(indices<closest)&(closest[closest]==indices)&legal[indices,closest]
            if take.any():
                pairs.append(np.column_stack((rows[take],rows[closest[take]]))+off[loc])
    edges=np.concatenate(pairs)
    if np.unique(edges).size!=edges.size or not (feeds[edges[:,0]]==feeds[edges[:,1]]).all():
        raise ValueError("The compared pairs must be disjoint and internal to a feed")
    return edges.T


def swaps(base, preference, pairs):
    a,b=pairs
    reverse=((preference[a]>preference[b]) & (base[a]<base[b])) | ((preference[a]<preference[b]) & (base[a]>base[b]))
    left,right=a[reverse],b[reverse]
    result=base.copy()
    result[left],result[right]=base[right],base[left]
    return result


def scorer(keys,y,mask,judge):
    f,i=(keys[k].to_numpy()[mask] for k in ev.KEY)
    return lambda pred:ev.assess(pred[mask],f,i,y[mask],judge)


def validate():
    keys,off,raw,_,_=profiles("val")
    pairs=pair_indices("val",keys,off)
    with np.load(ev.DATA) as pack:
        d=dict(pack)
    signals,origins=official.forecasts(keys,d)
    graph=averages.raw_model(raw,"mean","pool",off)
    incumbent=ev.parent_validation(d,json.loads((ev.kernel.HERE/"submission.json").read_text()))
    base=after_fullft.half(incumbent,graph,off)
    judge=ev.official_scorer()
    cal=np.repeat(d["cal"],np.diff(off))
    kc,yc,oc,parents=calibration_data()
    if not keys.filter(pl.Series(cal)).cast(kc.schema).equals(kc):
        raise ValueError("Wrong calibration keys")
    np.testing.assert_array_equal(yc,d["y"][cal])
    inner=base.copy()
    inner[cal]=after_fullft.half(parents["chronological_refit"],graph[cal],oc)
    measure=scorer(keys,d["y"],cal,judge)
    curve=[measure(swaps(inner,history.mixing(inner,signals["real"],off,w),pairs))["summary"]["ndcg"] for w in GRID]
    np.testing.assert_allclose(curve[0],.3744081237623924,atol=1e-12,rtol=0)
    weight=GRID[int(np.argmax(curve))]
    ev.write_report(HERE/"selection.json",dict(weight=weight,curve=curve,grid=GRID,scores_sha=origins,
                    clean_calibration_sha=ev.sha(official.chronological.SCORES),protocol=ev.sha(HERE/"protocol.md")))
    card,_=against_swa.issued()
    oracle=swaps(base,d["y"],pairs)
    a,b=pairs
    choices={w:{name:swaps(base,history.mixing(base,s,off,w),pairs) for name,s in signals.items()}
             for w in {weight,.25}}
    waves={}
    for w in ("early","late"):
        mask=np.repeat(d[w],np.diff(off))
        measure=scorer(keys,d["y"],mask,judge)
        ref,best=measure(base),measure(oracle)
        np.testing.assert_allclose(ref["summary"]["ndcg"],card["waves"][w]["ndcg"]["mean"],atol=1e-12,rtol=0)
        chosen=mask[a]
        mixed=chosen & (d["y"][a]!=d["y"][b])
        results={}
        for tag,coeff in (("selected",weight),("fixed_quarter",.25)):
            real,sham=[measure(choices[coeff][name]) for name in ("real","shuffled")]
            results[tag]=dict(ndcg=real["summary"]["ndcg"],vs_swa=history.paired(real,ref,d["y"][mask]),
                              vs_sham=history.paired(real,sham,d["y"][mask]))
        waves[w]=dict(feeds=int(d[w].sum()),pairs=int(chosen.sum()),one_positive_pairs=int(mixed.sum()),
                      oracle=history.paired(best,ref,d["y"][mask]),baseline=ref["summary"]["ndcg"],**results)
    eligible=all(v["selected"][k]["delta"]>0 for v in waves.values() for k in ("vs_swa","vs_sham"))
    result=dict(weight=weight,waves=waves,eligible=eligible,selection_sha=ev.sha(HERE/"selection.json"),public=None)
    ev.write_report(HERE/"validation.json",result)
    print("Neighbor choice",weight,{w:(v["pairs"],v["one_positive_pairs"],v["oracle"]["delta"],
          v["selected"]["vs_swa"]["delta"],v["fixed_quarter"]["vs_swa"]["delta"]) for w,v in waves.items()},flush=True)
    return result


def release(result):
    keys,off=seed_pool.canonical("test")
    _,current=against_swa.issued()
    base=ev.keyed_scores(current,keys)
    pairs=pair_indices("test",keys,off)
    ck=data.WORK/"real.pt"
    if ev.sha(ck)!=json.loads((data.HERE/"real.json").read_text())["sha"]:
        raise ValueError("Different trained preference weights")
    model=fit.pretrained().eval()
    model.load_state_dict(torch.load(ck,map_location="cpu",weights_only=True),strict=True)
    frame=history.predict(model,"test",keys,np.zeros(len(off)-1,int))
    values=swaps(base,history.mixing(base,frame["actual"].to_numpy(),off,result["weight"]),pairs)
    out=HERE/"submission-swa512-nearest-pairs.parquet"
    with TemporaryDirectory(dir=HERE) as tmp:
        path=Path(tmp)/"submit.parquet"
        ev.write_submission(keys.with_columns(pl.Series("score",values)),ev.TEMPLATE,path)
        content,template=map(pl.read_parquet,(path,ev.TEMPLATE))
        if content.schema!=template.schema or not content.select(ev.KEY).equals(template.select(ev.KEY)):
            raise ValueError("Test schema or order differs")
        np.testing.assert_array_equal(ev.keyed_scores(path,keys).view("u4"),values.view("u4"))
        os.replace(path,out)
    ev.write_report(HERE/"submission.json",dict(sha=ev.sha(out),rows=len(keys),feeds=len(off)-1,pairs=pairs.shape[1],
                    parent=ev.sha(current),validation_sha=ev.sha(HERE/"validation.json")))


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    result=validate()
    if result["eligible"]:
        release(result)
