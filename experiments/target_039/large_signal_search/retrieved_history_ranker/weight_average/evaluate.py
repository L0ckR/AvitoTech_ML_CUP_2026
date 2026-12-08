"""Compare the averaged weights with their matched last snapshot and the actual issued CPU42/128."""
import argparse
import json

import numpy as np
import polars as pl
import torch

from . import collect, forecast
from .. import evaluate as ev, seed_pool
from ..collab_input.release_comparison import cpu_release

ISSUED_SHA = "01e46aefdfe3ac9a4b08f47def1eba6e22f50cd6148530d917e4248aebee1c8c"


def load_forecasts(split, end, release_kind=None):
    path = forecast.forecast(split, end, release_kind)
    keys, off = seed_pool.canonical(split)
    rows = pl.read_parquet(path)
    if not rows.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError("Unexpected prediction keys")
    return keys, off, {k:rows[k].to_numpy() for k in rows.columns if k not in ev.KEY}, ev.sha(path)


def raw_model(columns, state, member, off):
    if member != "pool":
        return columns[f"{state}{member}"]
    return ((ev.standardized(columns[f"{state}42"], off) +
             ev.standardized(columns[f"{state}666"], off)) * .5).astype("f4")


def issued_validation(keys, parent, off):
    receipt = json.loads((cpu_release.HERE / "cpu-42-128-submission.json").read_text())
    if receipt["sha256"] != ISSUED_SHA or ev.sha(cpu_release.OUT) != ISSUED_SHA:
        raise ValueError("Issued CPU42/128 has changed")
    path, note = cpu_release.checked_forecast("val", receipt["source_sha"])
    if receipt["val_prediction_sha"] != note["forecast_sha"] or receipt["weight"] != .5:
        raise ValueError("Issued CPU ensemble recipe has changed")
    raw = ev.keyed_scores(path, keys)
    pred = ev.mixture(parent, raw, ev.standardized(parent, off), ev.standardized(raw, off), .5)
    report = json.loads((cpu_release.HERE / "cpu-42-128-validation.json").read_text())
    return pred, report


def validate(end):
    keys, off, cols, forecast_sha = load_forecasts("val", end)
    with np.load(ev.DATA) as packed:
        data = dict(packed)
    parent = ev.parent_validation(data, json.loads((ev.kernel.HERE / "submission.json").read_text()))
    parent_z = ev.standardized(parent, off)
    baseline, issued = issued_validation(keys, parent, off)
    predictions = {"issued": baseline}
    for member in ("42", "666", "pool"):
        for state in ("last","mean"):
            raw = raw_model(cols, state, member, off)
            predictions[state + member] = ev.mixture(parent, raw, parent_z, ev.standardized(raw, off), .5)
    judge = ev.official_scorer()
    waves = {}
    for name in ev.GROUPS:
        mask = np.repeat(data[name], np.diff(off))
        f, i, y = (data[k][mask] for k in ("f", "i", "y"))
        result = {k:ev.assess(v[mask], f, i, y, judge) for k,v in predictions.items()}
        scores = {k:v["summary"]["ndcg"] for k,v in result.items()}
        np.testing.assert_allclose(scores["issued"], issued["waves"][name]["vs_issued"]["ndcg"], rtol=0, atol=1e-12)
        paired = {}
        for member in ("42","666","pool"):
            current, last = result["mean"+member], result["last"+member]
            paired[member] = dict(vs_last=ev.compare(current, last, y),
                                  vs_issued=ev.compare(current, result["issued"], y))
        waves[name] = dict(scores=scores, paired=paired)
    choice = None
    for candidate in ("pool","42"):
        if all(waves[w]["paired"][candidate][comp]["delta"] > 0
               for w in ("early","late") for comp in ("vs_issued","vs_last")):
            choice = candidate
            break
    result = dict(issued_sha=ISSUED_SHA, weight=.5, input_sha=forecast_sha, window_end=end,
                  waves=waves, selected=choice, control="final instantaneous weights seen at the same train horizon")
    ev.write_report(collect.HERE / f"results-{end}.json", result)
    print("window",end,"selected",choice,{w:waves[w]["scores"] for w in ("early","late")},flush=True)
    return result


def release(result):
    member, end = result["selected"], result["window_end"]
    if member is None:
        return None
    keys, off, columns, digest = load_forecasts("test", end, member)
    raw = raw_model(columns, "mean", member, off)
    path = collect.WORK / f"mean-{member}-{end}-raw-test.parquet"
    keys.with_columns(pl.Series("score", raw)).write_parquet(path)
    out = collect.HERE / f"submission-mean-weights-{member}-{end}.parquet"
    receipt = ev.build_test(path, out, result["weight"])
    receipt.update(test_forecast_sha=digest, validation_report_sha=ev.sha(collect.HERE/f"results-{end}.json"),
                   selected=member, weight=result["weight"], public=None)
    ev.write_report(collect.HERE / f"submission-{end}.json", receipt)
    print("release", str(out), receipt["sha256"], flush=True)
    return receipt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--end", type=int, choices=(200,256), required=True)
    cli.add_argument("--release", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    result = validate(args.end)
    if args.release:
        release(result)
