"""Compare the existing calibration-selected member to the actual temporal FT200 release."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from . import collect, evaluate as study, forecast
from .. import evaluate as ev, seed_pool
from ..grouped_adaptation import evaluate as adaptation


ISSUED_FT = "2570ff35f58fd69cf5db296898d8483c30dafb5fdcf54faa2aa30174d26b3894"


def half(a, b, offsets):
    return ev.mixture(a, b, ev.standardized(a, offsets), ev.standardized(b, offsets), .5)


def read_forecasts(path, keys, expected):
    digest = ev.sha(path)
    if digest != expected or digest != json.loads(path.with_suffix(".json").read_text())["sha256"]:
        raise ValueError(f"Wrong archived forecast in {path}")
    frame = pl.read_parquet(path)
    columns = {c:frame[c].to_numpy() for c in frame.columns if c not in ev.KEY}
    if (set(columns) != {"last42", "mean42", "last666", "mean666"} or
            not frame.select(ev.KEY).cast(keys.schema).equals(keys) or
            not all(x.dtype == np.float32 and np.isfinite(x).all() for x in columns.values())):
        raise ValueError("Wrong seed scores, nonfinite values, or different candidate keys")
    return columns


def fullft_external(keys, data, base):
    here = adaptation.run.HERE
    test = json.loads((here / "temporal-submission.json").read_text())
    audit = json.loads((here / "temporal-test-verified.json").read_text())
    report = json.loads((here / "temporal.json").read_text())
    if (test["sha256"] != ISSUED_FT or ev.sha(Path(test["path"])) != ISSUED_FT or
            audit["files_sha256"]["submission"] != ISSUED_FT or ev.sha(here / "temporal.json") != test["validation_sha"] or
            report["graph_side_ft_share"] != .5 or report["outer_parent_share"] != .5):
        raise ValueError("The reference FT release or its recipe changed")
    ext = data["early"] | data["late"]
    sizes = np.diff(data["off"])
    keep = np.repeat(ext, sizes)
    outer_keys = keys.filter(pl.Series(keep))
    off = np.r_[0, np.cumsum(sizes[ext])]
    tuned, hashes = adaptation.pooled("val", outer_keys, "temporal")
    if hashes != report["inputs"] or (len(off) - 1, len(outer_keys)) != (6880, 662210):
        raise ValueError("Different chronological FT validation forecasts")
    source = read_forecasts(forecast.forecast_path("val", 200), keys, report["source_file_sha"])
    neural = adaptation.neural_score({k:v[keep] for k,v in source.items()}, tuned, off)
    return half(base[keep], neural, off), ext, keep, report


def check(end):
    keys, off = seed_pool.canonical("val")
    with np.load(ev.DATA) as packed:
        data = dict(packed)
    path = collect.HERE / f"progress-{end}.json"
    selected = json.loads(path.read_text())
    name = selected["selected"]
    calibration = selected["waves"]["cal"]["ndcg"]
    if (selected["end"] != end or selected["weight"] != .5 or name != max(("last", "mean"), key=calibration.get) or
            selected["issued_sha"] != adaptation.run.ISSUED):
        raise ValueError("Unexpected documented calibration decision")
    raw = read_forecasts(forecast.forecast_path("val", end), keys, selected["validation_sha"])
    base = ev.parent_validation(data, json.loads((ev.kernel.HERE / "submission.json").read_text()))
    issued, ext, keep, reference = fullft_external(keys, data, base)
    contender = half(base, study.raw_model(raw, name, "pool", off), off)[keep]
    judge = ev.official_scorer()
    waves = {}
    for w in ("early", "late"):
        rows = np.repeat(data[w][ext], np.diff(off)[ext])
        f, i, y = (data[k][keep][rows] for k in ("f", "i", "y"))
        current, alternate = (ev.assess(x[rows], f, i, y, judge) for x in (issued, contender))
        baseline, candidate = (v["summary"]["ndcg"] for v in (current, alternate))
        np.testing.assert_allclose(baseline, reference["waves"][w]["candidate"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(candidate, selected["waves"][w]["ndcg"][name], atol=1e-12, rtol=0)
        paired = ev.compare(alternate, current, y)
        waves[w] = dict(feeds=int(data[w].sum()), issued_ft=baseline, candidate=candidate, **{
            k:paired[k] for k in ("delta", "top1_helped", "top1_hurt", "top1_changed", "feeds_helped", "feeds_hurt")})
    result = dict(end=end, member=name, calibration=calibration, progress_sha=ev.sha(path), raw_sha=selected["validation_sha"],
                  reference_test_sha=ISSUED_FT, ft_validation_inputs=reference["inputs"], waves=waves,
                  beats_fullft_both=all(v["delta"] > 0 for v in waves.values()))
    ev.write_report(collect.HERE / f"after-fullft-{end}.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--end", type=int, required=True)
    check(p.parse_args().end)
