"""Evaluate each clicked item against the nearest unclicked item actually shown in its category."""
import json

import numpy as np
import polars as pl

from . import data
from .. import evaluate as ev, seed_pool, train
from ..weight_average import after_fullft, evaluate as average, forecast
from ..v9_stream.complement16 import against_swa


def run():
    keys,off=seed_pool.canonical("val")
    card,_=against_swa.issued()
    with np.load(ev.DATA) as z:
        d=dict(z)
    raw=after_fullft.read_forecasts(forecast.forecast_path("val",512),keys,card["validation_sha"])
    parent=ev.parent_validation(d,json.loads((ev.kernel.HERE/"submission.json").read_text()))
    base=after_fullft.half(parent,average.raw_model(raw,"mean","pool",off),off)
    sig=pl.read_parquet(data.WORK/"val.parquet")
    if not sig.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError("Different exposure set")
    ids=d["f"][off[:-1]]
    true,swapped=sig["actual"].to_numpy(),sig["swapped"].to_numpy()
    bank=train.vectors("val")
    matches=[]
    for part in train.parts("val"):
        s=train.load_shard("val",part)
        ix=np.searchsorted(ids,s.feed)
        for j in np.flatnonzero(d["early"][ix]|d["late"][ix]):
            fi=ix[j]
            lo,hi=s.offset[j:j+2]
            table=np.searchsorted(d["i"][off[fi]:off[fi+1]],s.iid[lo:hi])+off[fi]
            np.testing.assert_array_equal(d["i"][table],s.iid[lo:hi])
            y=d["y"][table]
            np.testing.assert_array_equal(y,s.target[lo:hi])
            cat=s.cat[lo:hi]
            lookup=s.idx[lo:hi]
            available=lookup>=0
            vectors=np.zeros((len(y),128),"f4")
            vectors[available]=bank[lookup[available]]
            norms=np.linalg.norm(vectors,axis=1)
            available &= norms>0
            vectors/=np.maximum(norms,1)[:,None]
            for p in np.flatnonzero((y>0)&available):
                pool=np.flatnonzero((y==0)&(cat==cat[p])&available)
                if not len(pool):
                    continue
                cos=vectors[pool]@vectors[p]
                n=pool[np.lexsort((s.iid[lo:hi][pool],-cos))[0]]
                recent=s.hcat[j,:int(s.hlen[j])]
                hist=np.flatnonzero(recent==cat[p])
                age=int(hist[0]) if len(hist) else -1
                row=dict(feed=int(s.feed[j]),wave="early" if d["early"][fi] else "late",remote=age>=32,
                         candidate_cosine=float(vectors[p]@vectors[n]))
                for name,x in (("swa512",base),("pretrained",true),("swapped",swapped)):
                    a,b=x[table[p]],x[table[n]]
                    row[name]=float(a>b)+.5*float(a==b)
                matches.append(row)
    all_pairs=pl.DataFrame(matches)
    results={}
    for wave in ("early","late"):
        cells={}
        for name,expr in (("all",pl.lit(True)),("candidate_category_33_plus",pl.col("remote"))):
            part=all_pairs.filter((pl.col("wave")==wave)&expr)
            byfeed=part.group_by("feed").agg(pl.col("swa512","pretrained","swapped").mean())
            cells[name]=dict(feeds=len(byfeed),pairs=len(part),median_cosine=part["candidate_cosine"].median(),
                             macro_pair_accuracy=byfeed.select(pl.exclude("feed").mean()).to_dicts()[0])
        results[wave]=cells
    ev.write_report(data.HERE/"actual-choices.json",dict(waves=results,ranker_sha=ev.sha(data.HERE/"fit.json"),
                    pair_selection="nearest by content among unclicked observed same-category items; tie by item ID"))
    print(json.dumps(results,indent=2),flush=True)


if __name__=="__main__":
    run()
