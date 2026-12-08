"""Independently replay encodings and search for ranking changes from normalizing unchanged scores."""
import json
import numpy as np
import polars as pl

from . import evaluate as e, model as m
from ..sequential_transducer import data
from ..retrieved_history_ranker.popularity_light import exposure


def main():
    keys,off=e.seed_pool.canonical("val")
    emitted,_=e.inputs("val",keys)
    pred=pl.read_parquet(m.WORK/"val.parquet").sort(e.ev.KEY)
    bank=data.vectors("val")
    with np.load(m.WORK/"model.npz") as pack: weights=dict(pack)
    count=covered=0; max_err=0.;rng=np.random.default_rng(94931)
    for part in range(0,64,8):
        path=data.ROOT/"val"/f"{part:03d}"
        feeds,starts,uid,user,items,idx,cat=[np.load(path/(k+".npy"),mmap_mode="r") for k in ("feed","offset","uid","user","iid","idx","cat")]
        n=exposure.read("val",part)
        for j in rng.choice(len(feeds),8,replace=False):
            lo,hi=starts[j:j+2]
            rows=np.arange(lo,hi)
            stored=pred.filter(pl.col("feed_id")==int(feeds[j])).sort("item_id")
            byid={int(items[ix]):ix for ix in rows}
            u=user[j].astype("f8")
            c=int(np.argmax(weights["centres"].astype('f8')@u))
            v={ix:bank[int(idx[ix])].astype('f8') for ix in rows if idx[ix]>=0}
            v={ix:x/np.linalg.norm(x) for ix,x in v.items() if np.linalg.norm(x)>0}
            for obs in stored.iter_rows(named=True):
                ix=byid[obs["item_id"]]
                same=[k for k in v if cat[k]==cat[ix]]
                allowed=bool(0<n[ix]<=10 and uid[j]>0 and np.linalg.norm(u)>0 and ix in v and len(same)>1)
                assert allowed==obs['active']
                for k in e.ARMS:
                    direction=weights[k][cat[ix],c].astype('f8')
                    value=float(direction@(v[ix]-np.mean([v[p] for p in same],axis=0))) if allowed else 0.
                    max_err=max(max_err,abs(value-obs[k]))
                count+=1;covered+=int(allowed)
    if max_err>1e-7: raise ValueError("Independent scalar replay differs")
    with np.load(e.ev.DATA) as a: packed=dict(a)
    public=e.ev.parent_validation(packed,e.read(e.ev.kernel.HERE/'submission.json'))
    swa,_=e.frozen_mix.finalized_swa(keys,off,np.ones(len(keys),bool),public,off)
    zero={}
    for parent,base in (("public",public),("swa512",swa)):
        zd=e.ev.standardized(base,off).astype("f4")
        o=np.lexsort((packed["i"],packed["y"],-base,packed["f"]))
        z=np.lexsort((packed["i"],packed["y"],-zd,packed["f"]))
        zero[parent]=dict(mismatched_order_rows=int((o!=z).sum()),new_ties_raw_scores=int(((packed['f'][o][1:]==packed['f'][o][:-1])
              &(base[o][1:]!=base[o][:-1]) & (zd[o][1:]==zd[o][:-1])).sum()))
    result=dict(sampled_official_feeds=64,rows=count,eligible=covered,max_abs_score_error=max_err,zero_overlay_precision=zero,
                features_sha=m.sha(m.WORK/'val.parquet'),source_model_sha=m.sha(m.WORK/'model.npz'))
    m.freeze(m.HERE/'audit.json',result)
    print(result,flush=True)


if __name__=='__main__': main()
