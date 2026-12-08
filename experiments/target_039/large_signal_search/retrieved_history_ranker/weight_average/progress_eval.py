"""Monitor full training and compare the calibrated two-seed pool to the actual step-200 submission."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from . import collect, evaluate as study, forecast, full_validation, stream
from .transport.check import validation_scores
from .. import evaluate as ev
from ..collab_input import continue_graph as graph


def evaluate(end, release=False):
    keys, off, cols, digest = study.load_forecasts("val", end)
    with np.load(ev.DATA) as packed:
        data = dict(packed)
    ev.validate_groups(data)
    judge = ev.official_scorer()
    parent = ev.parent_validation(data, json.loads((ev.kernel.HERE / "submission.json").read_text()))
    baseline, _, record = validation_scores(data)
    card = json.loads((collect.HERE / "endpoint-200.json").read_text())["release"]
    if ev.sha(Path(card["path"])) != card["sha256"]:
        raise ValueError("Step-200 submission and receipt differ")
    zparent = ev.standardized(parent, off)
    predictions = {"issued200": baseline}
    for state in ("last", "mean"):
        raw = study.raw_model(cols, state, "pool", off)
        predictions[state] = ev.mixture(parent, raw, zparent, ev.standardized(raw, off), .5)
    waves = {}
    for name in ("cal", "early", "late"):
        mask = np.repeat(data[name], np.diff(off))
        f, i, y = (data[k][mask] for k in ("f", "i", "y"))
        scores = {k: ev.assess(v[mask], f, i, y, judge) for k, v in predictions.items()}
        ndcg = {k: s["summary"]["ndcg"] for k, s in scores.items()}
        np.testing.assert_allclose(ndcg["issued200"], record["waves"][name]["scores"]["lastpool"], rtol=0, atol=1e-12)
        if name == "cal":
            selected = max(("last", "mean"), key=ndcg.get)
        waves[name] = dict(ndcg=ndcg, selected_vs_issued=ev.compare(scores[selected], scores["issued200"], y))
    eligible = all(w["selected_vs_issued"]["delta"] > 0 for w in waves.values())
    result = dict(end=end, validation_sha=digest, issued_sha=card["sha256"], selected=selected, weight=.5,
                  waves=waves, eligible=eligible, public=None)
    if release and eligible:
        file = collect.HERE / f"submission-graph-{selected}-pool-{end}.parquet"
        mode = "lastpool" if selected == "last" else "pool"
        keys, off, cols, test_sha = study.load_forecasts("test", end, mode)
        raw = study.raw_model(cols, selected, "pool", off)
        path = collect.WORK / f"window-{selected}-pool-{end}-test.parquet"
        keys.with_columns(pl.Series("score", raw)).write_parquet(path)
        result.update(release=ev.build_test(path, file, .5), test_forecast_sha=test_sha)
    ev.write_report(collect.HERE / f"progress-{end}.json", result)
    full_validation.full(end)
    print(end, selected, {k: v["selected_vs_issued"]["delta"] for k, v in waves.items()}, flush=True)


def ready(end):
    for seed in collect.SEEDS:
        if json.loads((graph.job_for(seed) / "progress.json").read_text())["index"] < end:
            return False
        path = stream.bundle(seed, end)
        if not path.exists() or torch.load(path, map_location="cpu", weights_only=True)["index"] != end:
            return False
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--end", type=int, choices=(200, 256, *stream.ENDS))
    p.add_argument("--watch", action="store_true")
    p.add_argument("--release", action="store_true")
    args = p.parse_args()
    if args.watch == (args.end is not None):
        p.error("Specify either --end or --watch")
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    if args.watch:
        for end in stream.ENDS:
            while not ready(end):
                time.sleep(30)
            evaluate(end, args.release)
    else:
        evaluate(args.end, args.release)
