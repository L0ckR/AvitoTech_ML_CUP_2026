"""Attribute the predeclared 1/16 history blend to the author's observed return segments."""
import json

import numpy as np
import polars as pl

from . import data, evaluate
from .. import evaluate as ev, seed_pool
from ..v9_stream.complement16 import against_swa
from ..weight_average import after_fullft, evaluate as averages, forecast
from ..weight_average.segment_gap import measure


def run():
    report=json.loads((data.HERE/"validation.json").read_text())
    keys,off=seed_pool.canonical("val")
    with np.load(ev.DATA) as archive:
        d=dict(archive)
    labels,_,_,_,_=measure.labels(d,json.loads((measure.HERE/"count-inputs.json").read_text()))
    card,_=against_swa.issued()
    raw=after_fullft.read_forecasts(forecast.forecast_path("val",512),keys,card["validation_sha"])
    parent=ev.parent_validation(d,json.loads((ev.kernel.HERE/"submission.json").read_text()))
    base=after_fullft.half(parent,averages.raw_model(raw,"mean","pool",off),off)
    features=pl.read_parquet(data.WORK/"val.parquet")
    if not keys.equals(features.select(ev.KEY).cast(keys.schema)):
        raise ValueError("Different validation candidates")
    chosen=evaluate.mixing(base,features["actual"].to_numpy(),off,1/16)
    swapped=evaluate.mixing(base,features["swapped"].to_numpy(),off,1/16)
    g=[ev.assess(values,d["f"],d["i"],d["y"])["ndcg"] for values in (base,chosen,swapped)]
    results={}
    for wave in ("early","late"):
        keep=d[wave]
        np.testing.assert_allclose(g[1][keep].mean(),report["waves"][wave]["fixed_1_16"]["ndcg"],rtol=0,atol=1e-12)
        rows={}
        for axis in ("pos cat novelty [L]","pos popularity luo (max) [L]"):
            cells={}
            for name in sorted(np.unique(labels[axis])):
                part=keep & (labels[axis]==name)
                if part.any():
                    cells[name]=dict(feeds=int(part.sum()),vs_swa=float((g[1]-g[0])[part].mean()),
                                     vs_swapped=float((g[1]-g[2])[part].mean()))
            if sum(v["feeds"] for v in cells.values())!=keep.sum():
                raise ValueError("Missing segment")
            rows[axis]=cells
        results[wave]=rows
    ev.write_report(data.HERE/"segments.json",dict(dose=1/16,descriptive_only=True,waves=results))
    print(json.dumps({w:results[w]["pos cat novelty [L]"] for w in results},indent=2),flush=True)


if __name__=="__main__":
    run()
