"""Audit outcome-conditioned pair selection against a graph formed entirely before reading outcomes."""
import json

import numpy as np
import polars as pl

from . import data, fit
from ... import evaluate as ev, seed_pool, train
from ...v9_stream.complement16 import against_swa
from ...weight_average import after_fullft, evaluate as average, forecast


def pair_graph(s, j, bank):
    lo,hi = s.offset[j:j+2]
    idx,item,cat,y = [v[lo:hi] for v in (s.idx,s.iid,s.cat,s.target)]
    v=np.zeros((hi-lo,128),"f4")
    present=idx>=0
    v[present]=bank[idx[present]]
    norm=np.linalg.norm(v,axis=1)
    valid=norm>0
    v/=np.maximum(norm,1)[:,None]
    observers=[]
    for c in np.unique(cat[valid]):
        sub=np.flatnonzero((cat==c)&valid)
        if len(sub)<2:
            continue
        sub=sub[np.argsort(item[sub],kind="stable")]
        sim=v[sub]@v[sub].T
        np.fill_diagonal(sim,-np.inf)
        nn=sim.argmax(axis=1)
        a=np.arange(len(sub))
        # Label-free topology is completely defined at this point.
        mutual=(nn[nn]==a)&(a<nn)
        for k in np.flatnonzero(mutual):
            x,z=sub[k],sub[nn[k]]
            if y[x]!=y[z]:
                observers.append((int(x+lo) if y[x] else int(z+lo),int(z+lo) if y[x] else int(x+lo)))
    return np.asarray(observers,dtype="i4").reshape(-1,2)


def main():
    established=json.loads((data.HERE/"official.json").read_text())
    keys,off=seed_pool.canonical("val")
    with np.load(ev.DATA) as archive:
        d=dict(archive)
    card,_=against_swa.issued()
    raw=after_fullft.read_forecasts(forecast.forecast_path("val",512),keys,card["validation_sha"])
    kernel=ev.parent_validation(d,json.loads((ev.kernel.HERE/"submission.json").read_text()))
    scores={"swa512":after_fullft.half(kernel,average.raw_model(raw,"mean","pool",off),off)}
    scores.update({n:ev.keyed_scores(data.WORK/f"val-{n}.parquet",keys) for n in ("real","shuffled")})
    old=pl.read_parquet(data.history.WORK/"val.parquet")
    if not old.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError("Wrong old pair candidates")
    scores["pretrained"]=old["actual"].to_numpy()
    feeds=d["f"][off[:-1]]
    bank=train.vectors("val")
    links={w:[] for w in ("early","late")}
    for p in train.parts("val"):
        s=train.Shard("val",p)
        fi=np.searchsorted(feeds,s.feed)
        np.testing.assert_array_equal(feeds[fi],s.feed)
        for j in np.flatnonzero(d["early"][fi]|d["late"][fi]):
            f=fi[j]
            pairs=pair_graph(s,j,bank)
            if not len(pairs):
                continue
            lo,hi=off[f:f+2]
            ids=np.searchsorted(d["i"][lo:hi],s.iid[pairs])+lo
            np.testing.assert_array_equal(s.iid[pairs],d["i"][ids])
            links["early" if d["early"][f] else "late"].append(np.column_stack((np.full(len(pairs),f),ids)))
    out={}
    for w,parts in links.items():
        f,p,n=np.concatenate(parts).T
        _,ctx=np.unique(f,return_inverse=True)
        measured={k:fit.accuracy((x[p]>x[n])+.5*(x[p]==x[n]),ctx) for k,x in scores.items()}
        orig=established["waves"][w]["matched_pair_accuracy"]
        out[w]=dict(feeds=len(np.unique(f)),pairs=len(f),fraction_original_covered=len(f)/orig["real"]["pairs"],
                    accuracy={k:v["pair_macro"] for k,v in measured.items()},
                    original_accuracy={k:v["pair_macro"] for k,v in orig.items()})
    ev.write_report(data.HERE/"pair-selection.json",dict(conditional_on_one_positive=True,
                    graph="Mutual nearest neighbours by cosine within the full observed category, all item IDs tie-broken before reading labels.",
                    trained_weights_frozen=True,source=ev.sha(data.HERE/"official.json"),waves=out))
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
