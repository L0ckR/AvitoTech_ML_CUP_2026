"""Recover original pool sizes and exactly replay the candidate reordering of the feature cache."""
from pathlib import Path
import json
import numpy as np
import polars as pl
from ..all_shards_boost.stage import WORK as CACHE, PARTS
from ..prospective_choices.stage import WORK as RAW

HERE=Path(__file__).resolve().parent
WORK=Path("/tmp/avito-full-list-sampling")


def prepare():
    WORK.mkdir(exist_ok=True)
    files=list(json.loads((RAW/"inventory.json").read_text()).values())
    assert len(files)==512
    raw=(pl.scan_parquet(files).select("feed_id",pl.col("item_id").list.len().alias("n"),
         pl.col("item_id").list.n_unique().alias("unique"),pl.col("item_id").list.min().alias("min"),
         pl.col("target").list.eval(pl.element().cast(pl.Int32)).list.sum().alias("positive"))
         .collect(engine="streaming").sort("feed_id"))
    assert raw["feed_id"].n_unique()==len(raw)
    ids=raw["feed_id"].to_numpy()
    detail={}
    for name in ("old","added"):
        with np.load(PARTS[name]) as src:
            f=src["feed"];mask=src["mask"];winner=src["target"];slot=src["slot"]
        np.testing.assert_array_equal(np.load(CACHE/name/"feed.npy"),f)
        pick=np.searchsorted(ids,f)
        np.testing.assert_array_equal(ids[pick],f)
        n,unique,minimum,pos=[raw[k].to_numpy()[pick] for k in ("n","unique","min","positive")]
        valid=(n==unique)&(minimum>0)&(pos>0)&(pos<n)
        neg=(n-pos).astype("i4"); size=mask.sum(1)
        assert np.array_equal(size[valid],1+np.minimum(7,neg[valid]))
        off=np.load(CACHE/name/"offsets.npy")
        y=np.load(CACHE/name/"y.npy",mmap_mode="r")
        replay=np.random.default_rng(712612)
        indices=np.full(mask.shape,-1,"i4")
        for a in range(0,len(f),8192):
            s=slice(a,a+8192); mm=mask[s]; nn=size[s]
            order=np.argsort(replay.random(mm.shape,dtype="f4")+2*(~mm),axis=1)
            rr,cc=np.nonzero(np.arange(8)<nn[:,None])
            idx=off[a+rr]+cc
            original=order[rr,cc]
            assert np.array_equal(y[idx],winner[a+rr,original])
            indices[a+rr,original]=idx
        assert ((indices>=0)==mask).all()
        np.savez(WORK/(name+".npz"),idx=indices,valid=valid,neg=neg,pos=pos,n=n,
                 winner_slot=slot[:,0], sampled_slot=slot,feed=f)
        detail[name]=dict(feeds=len(f),usable=int(valid.sum()),source_candidates=int(n[valid].sum()),
                          positives=int(pos[valid].sum()),sampled_candidates=int(size[valid].sum()),
                          median_negative_count=float(np.median(neg[valid])),
                          original_mass_of_three_near=float(np.minimum(1,3/neg[valid]).mean()),
                          naive_mass_of_three_near=float((np.minimum(neg[valid],3)/np.minimum(neg[valid],7)).mean()))
    (HERE/"inventory.json").write_text(json.dumps(detail,indent=2)+"\n")
    print(detail,flush=True)


if __name__=="__main__":
    prepare()
