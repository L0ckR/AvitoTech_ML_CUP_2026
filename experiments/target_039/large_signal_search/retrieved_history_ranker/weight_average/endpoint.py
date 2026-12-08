"""Usual calibrated checkpoint comparison when the weight-averaging experiment fails its release rule."""
import argparse
import json

import polars as pl
import torch

from . import collect, evaluate as study
from .. import evaluate as ev


def run(end):
    path = collect.HERE / f"results-{end}.json"
    report = json.loads(path.read_text())
    if report["selected"] is not None:
        return
    waves = report["waves"]
    member = max(("pool", "42", "666"), key=lambda name:waves["cal"]["scores"]["last"+name])
    diffs = {w:row["scores"]["last"+member]-row["scores"]["issued"] for w,row in waves.items()}
    result = dict(member=member, weight=.5, reference_sha=study.ISSUED_SHA, delta_vs_issued=diffs,
                  eligible=all(diffs[w]>0 for w in ("early","late")), comparison_sha=ev.sha(path))
    record = collect.HERE/f"endpoint-{end}.json"
    ev.write_report(record, result)
    print("endpoint", end, member, diffs, flush=True)
    if not result["eligible"]:
        return
    keys, off, cols, forecast_sha = study.load_forecasts("test", end, "last"+member)
    raw = study.raw_model(cols, "last", member, off)
    pred = collect.WORK / f"last-{member}-{end}-raw-test.parquet"
    keys.with_columns(pl.Series("score", raw)).write_parquet(pred)
    file = collect.HERE / f"submission-graph-{member}-{end}.parquet"
    result.update(release=ev.build_test(pred, file, .5), test_forecast_sha=forecast_sha, public=None)
    ev.write_report(record, result)
    print(result["release"]["path"], flush=True)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--end",type=int,choices=(200,256),required=True)
    args=cli.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    run(args.end)
