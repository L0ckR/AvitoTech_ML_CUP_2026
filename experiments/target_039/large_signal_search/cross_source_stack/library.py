"""Align frozen production-only expert outputs by official candidate identity."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from ..exact_covisits.recent.evaluate import arrays
from ..target_guided_updates.evaluate import digest

HERE=Path(__file__).resolve().parent
WORK=Path("/tmp/avito-cross-source-stack")
WORK.mkdir(exist_ok=True)
SUP=Path("/tmp/avito-supervised-item-identity")
CHOICE=Path("/tmp/avito-choice-expert")
KEYS=["feed_id","item_id"]


def keyed(path, keys, names):
    frame=pl.read_parquet(path,columns=[*KEYS,*names]).sort(KEYS)
    assert frame.select(KEYS).cast(keys.schema).equals(keys),path
    out=frame.select(names).to_numpy().astype("f4")
    assert np.isfinite(out).all(),path
    return out


def gather(split):
    keys,first,recent=arrays(split)
    strongfile=WORK/f"strong-{split}.parquet"
    strongcols=["r02_source","catboost_source","hstu_source"]
    info=json.loads((HERE/"strong.json").read_text())
    assert info.get("primary_columns",strongcols)==strongcols
    signals={};traces={}
    def read(path,names,final):
        a=keyed(path,keys,names)
        traces[str(path)]=digest(path)
        signals.update({tag:a[:,j] for j,tag in enumerate(final)})
    read(strongfile,strongcols,strongcols)
    if split=="val":
        read(CHOICE/"validation-predictions-equal-42-666.parquet",["direct","intrinsic"],["choice_direct","choice_intrinsic"])
    else:
        a=keyed(CHOICE/"test-predictions-42.parquet",keys,["direct","intrinsic"])
        b=keyed(CHOICE/"test-predictions-666.parquet",keys,["direct","intrinsic"])
        a=(a.astype("f8")+b)/2
        for j,k in enumerate(("choice_direct","choice_intrinsic")):signals[k]=a[:,j].astype("f4")
        for seed in (42,666):
            p=CHOICE/f"test-predictions-{seed}.parquet";traces[str(p)]=digest(p)
    signals["covisit_old"]=first.astype("f4");signals["covisit_recent"]=recent.astype("f4")
    core=tuple(signals)
    read(SUP/f"values-{split}.parquet",["popularity","personal"],["item_popularity","item_choice"])
    read(SUP/"crossed-categories/numeric-transfer"/f"values-{split}.parquet",["personal"],["cross_numeric"])
    read(SUP/"trajectory-choice"/f"values-{split}.parquet",["real","bag"],["history_sequence","history_bag"])
    if split=="val":
        read(Path("/tmp/avito-conditional-audience/recent-val.parquet"),["real_content","real_id"],["audience_content","audience_id"])
        with np.load(CHOICE/"val.npz") as z:
            assert np.array_equal(z["item"],keys["item_id"]) and np.array_equal(np.repeat(z["feed"],np.diff(z["offset"])),keys["feed_id"])
        for kind in ("organic","choice"):
            p=Path("/tmp/avito-basket-conditional")/(kind+"-val.npz")
            with np.load(p) as z:signals["basket_"+kind]=z["full"].astype("f4")
            traces[str(p)]=digest(p)
    else:
        hist=["audience_content","audience_id","basket_organic","basket_choice"]
        read(WORK/"history-test.parquet",hist,hist)
    for v in signals.values():assert len(v)==len(keys) and np.isfinite(v).all()
    return keys,signals,core,traces
