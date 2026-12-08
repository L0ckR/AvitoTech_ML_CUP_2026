"""Choose the network fine-tune share on an earlier, buyer-purged calibration wave."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import polars as pl

from .. import evaluate as ft, progress, run
from ... import evaluate as ev, seed_pool
from ...transfer_audit import chronological
from ...weight_average import after_fullft as reference, collect

HERE = Path(__file__).resolve().parent
GRID = (.5, .25, .75, 0., 1.)


def freeze():
    keys, y, off, parents = chronological.calibration_data()
    all_keys, _ = seed_pool.canonical("val")
    raw, source = progress.endpoints("val", 200, all_keys)
    with np.load(ev.DATA) as data:
        select = np.repeat(data["cal"], np.diff(data["off"]))
    if not all_keys.filter(pl.Series(select)).cast(keys.schema).equals(keys):
        raise ValueError("Different calibration candidates")
    raw = {name:x[select] for name,x in raw.items()}
    tuned, origins = ft.pooled("val", keys, "inner_temporal")
    for seed in collect.SEEDS:
        meta = json.loads((run.WORK / "inner_temporal" / f"{seed}-val.json").read_text())
        if (meta["source"] != source["config"]["sources"][str(seed)][-1] or meta["fold"] != -2
                or meta["fit_feeds"] != 3769 or meta["held_feeds"] != 2524):
            raise ValueError("Incorrect source or training roster for nested selection")
    f, i = [keys[k].to_numpy() for k in ev.KEY]
    judge = ev.official_scorer()
    curve = []
    for weight in GRID:
        candidate = reference.half(parents["chronological_refit"], ft.neural_score(raw,tuned,off,weight), off)
        curve.append(ev.assess(candidate, f, i, y, judge)["summary"]["ndcg"])
    result = dict(selected=GRID[np.argmax(curve)], grid=GRID, cal_full_ndcg=curve, outer_weight=.5,
                  inner_fit=3769, calibration_feeds=len(off)-1, calibration_rows=len(y), inputs=origins,
                  source_sha=source["sha256"], surrogate_sha=ev.sha(chronological.SCORES),
                  protocol_sha=ev.sha(HERE/"protocol.md"))
    path = HERE/"selection.json"
    if path.exists() and json.loads(path.read_text()) != {**result,"grid":list(GRID)}:
        raise ValueError("Cannot replace a previously frozen selection")
    ev.write_report(path, result)
    print("calibration", result["selected"], curve, flush=True)
    return result["selected"]


def validate(weight):
    keys, off = seed_pool.canonical("val")
    with np.load(ev.DATA) as archive:
        data = dict(archive)
    base = ev.parent_validation(data,json.loads((ev.kernel.HERE/"submission.json").read_text()))
    issued, ext, keep, prior = reference.fullft_external(keys,data,base)
    raw, _ = progress.endpoints("val",200,keys)
    raw = {name:x[keep] for name,x in raw.items()}
    held = np.r_[0,np.diff(off)[ext].cumsum()]
    tuned, inputs = ft.pooled("val",keys.filter(pl.Series(keep)),"temporal")
    at = lambda w: reference.half(base[keep],ft.neural_score(raw,tuned,held,w),held)
    np.testing.assert_array_equal(at(.5),issued)
    candidate = at(weight)
    judge = ev.official_scorer()
    waves = {}
    for w in ("early","late"):
        rows = np.repeat(data[w][ext],np.diff(held))
        f,i,y = [data[k][keep][rows] for k in ("f","i","y")]
        before, after = [ev.assess(s[rows],f,i,y,judge) for s in (issued,candidate)]
        np.testing.assert_allclose(before["summary"]["ndcg"],prior["waves"][w]["candidate"],rtol=0,atol=1e-12)
        waves[w] = dict(issued=before["summary"]["ndcg"], selected=after["summary"]["ndcg"], **ev.compare(after,before,y))
    result = dict(weight=weight, selection_sha=ev.sha(HERE/"selection.json"), issued_sha=reference.ISSUED_FT,
                  inputs=inputs, waves=waves, eligible=all(v["delta"]>0 for v in waves.values()))
    ev.write_report(HERE/"validation.json",result)
    print("external", {k:v["delta"] for k,v in waves.items()}, flush=True)
    return result


def release(result):
    if not result["eligible"]:
        return
    keys,off = seed_pool.canonical("test")
    path = collect.WORK/"200-test-lastpool.parquet"
    card = json.loads((collect.HERE/"endpoint-200.json").read_text())
    frame = pl.read_parquet(path)
    if ev.sha(path) != card["test_forecast_sha"] or not frame.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError("Unexpected archived test source")
    raw = {name:frame[name].to_numpy() for name in ("last42","last666")}
    tuned,origins = ft.pooled("test",keys,"temporal")
    neural = ft.neural_score(raw,tuned,off,result["weight"])
    payload = run.WORK/"chronological-share-test.parquet"
    run.save_scores(keys.with_columns(pl.Series("score",neural)),payload)
    receipt = ev.build_test(payload,HERE/"submission-graph200-chronological-share.parquet",.5)
    ev.write_report(HERE/"test.json",dict(**receipt,inputs=origins,weight=result["weight"],
                                          validation_sha=ev.sha(HERE/"validation.json")))
    print(receipt["path"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", action="store_true")
    parser.add_argument("--wait", action="store_true", help="Wait for both independently trained inner seeds")
    args = parser.parse_args()
    if args.wait:
        while not all((run.WORK/"inner_temporal"/f"{seed}-val.json").exists() for seed in collect.SEEDS):
            time.sleep(10)
    selected = freeze()
    out = validate(selected)
    if args.release:
        release(out)
