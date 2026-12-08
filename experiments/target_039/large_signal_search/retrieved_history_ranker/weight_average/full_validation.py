"""Place source-only point estimates and within-seed weight averages on the full validation scale."""
import argparse
import json

import numpy as np
import polars as pl

from . import collect, evaluate as study, forecast
from .. import evaluate as ev, seed_pool


def full(end):
    path = forecast.forecast_path("val", end)
    digest = ev.sha(path)
    if json.loads(path.with_suffix(".json").read_text())["sha256"] != digest:
        raise ValueError("Validation predictions have changed")
    frame = pl.read_parquet(path)
    keys, off = seed_pool.canonical("val")
    if not frame.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError("Invalid validation candidate keys")
    f, i = (keys[col].to_numpy() for col in ev.KEY)
    with np.load(ev.DATA) as packed:
        y = packed["y"]
    judge = ev.official_scorer()
    columns = {c:frame[c].to_numpy() for c in frame.columns if c not in ev.KEY}
    scores = {}
    for member in ("42","666","pool"):
        for state in ("mean","last"):
            pred = study.raw_model(columns, state, member, off)
            scores[state+member] = ev.assess(pred, f, i, y, judge)["summary"]["ndcg"]
    doc = dict(feeds=len(off)-1, rows=len(y), split="complete official val", raw_sha=digest, ndcg=scores)
    ev.write_report(collect.HERE / f"standalone-{end}.json", doc)
    print(doc, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--end", type=int, choices=(200,256), required=True)
    full(cli.parse_args().end)
