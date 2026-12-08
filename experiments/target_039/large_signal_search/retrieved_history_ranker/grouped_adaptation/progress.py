"""Compare matched chronological adaptation across the same two training trajectories."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from . import evaluate as ft, run
from .. import evaluate as ev, seed_pool
from ..weight_average import after_fullft as ref, evaluate as study, forecast


def endpoints(split, stage, keys):
    path = forecast.forecast_path(split, stage)
    if split == "test":
        path = forecast.forecast(split, stage, "lastpool")
    receipt = json.loads(path.with_suffix(".json").read_text())
    if receipt["config"]["window_end"] != stage or receipt["sha256"] != ev.sha(path):
        raise ValueError("Source and recorded stage/forecast SHA differ")
    frame = pl.read_parquet(path, columns=[*ev.KEY, "last42", "last666"])
    if not frame.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError("Source and official candidate keys differ")
    return {k:frame[k].to_numpy() for k in ("last42", "last666")}, receipt


def tuned_scores(split, stage, keys, off, raw, receipt):
    tuned, files = ft.pooled(split, keys, "temporal", stage)
    for seed in (42, 666):
        meta = json.loads((run.work_for(stage) / "temporal" / f"{seed}-{split}.json").read_text())
        inputs = meta.get("prediction_inputs_sha")
        if stage == 200 and split == "val" and inputs is None:
            inputs = meta["fit_inputs_sha"]
        if (meta["source"] != receipt["config"]["sources"][str(seed)][-1]
                or meta["fit_feeds"] != 7533 or meta["fold"] != -1
                or inputs != ev.sha(run.HERE / f"inputs-{split}.json")):
            raise ValueError("Source checkpoint, temporal split or inputs changed")
    return ft.neural_score(raw, tuned, off), files


def validate(stage):
    keys, off = seed_pool.canonical("val")
    with np.load(ev.DATA) as packed:
        data = dict(packed)
    ev.validate_groups(data)
    base = ev.parent_validation(data, json.loads((ev.kernel.HERE / "submission.json").read_text()))
    issued, ext, keep, previous = ref.fullft_external(keys, data, base)
    raw, receipt = endpoints("val", stage, keys)
    sizes = np.diff(off)[ext]
    held = np.r_[0, sizes.cumsum()]
    raw = {k:v[keep] for k,v in raw.items()}
    neural, hashes = tuned_scores("val", stage, keys.filter(pl.Series(keep)), held, raw, receipt)
    candidate = ref.half(base[keep], neural, held)
    source_only = study.raw_model(raw, "last", "pool", held)
    source_with_parent = ref.half(base[keep], source_only, held)
    judge = ev.official_scorer()
    waves = {}
    for w in ("early", "late"):
        m = np.repeat(data[w][ext], sizes)
        args = [data[k][keep][m] for k in ("f", "i", "y")]
        scores = {name:ev.assess(s[m], *args, judge) for name, s in
                  [("issued_ft200", issued), ("matched_without_ft", source_with_parent),
                   ("candidate", candidate), ("source_only", source_only), ("source_and_ft", neural)]}
        ndcg = {k:v["summary"]["ndcg"] for k,v in scores.items()}
        np.testing.assert_allclose(ndcg["issued_ft200"], previous["waves"][w]["candidate"], atol=1e-12, rtol=0)
        if stage == 200:
            np.testing.assert_array_equal(issued[m], candidate[m])
        waves[w] = dict(feeds=int(data[w].sum()), scores=ndcg,
                        vs_ft200=ev.compare(scores["candidate"], scores["issued_ft200"], args[-1]),
                        vs_same_stage=ev.compare(scores["candidate"], scores["matched_without_ft"], args[-1]))
    result = dict(stage=stage, source_sha=receipt["sha256"], adapted=hashes, reference_test_sha=ref.ISSUED_FT,
                  graph_ft_share=.5, parent_share=.5, waves=waves,
                  eligible=all(w["vs_ft200"]["delta"] > 0 and w["vs_same_stage"]["delta"] > 0
                               for w in waves.values()), public=None)
    ev.write_report(run.HERE / f"temporal-stage-{stage}.json", result)
    print(stage, {k:v["vs_ft200"]["delta"] for k,v in waves.items()}, flush=True)
    return result


def build(stage, result):
    if not result["eligible"]:
        return
    keys, off = seed_pool.canonical("test")
    raw, receipt = endpoints("test", stage, keys)
    neural, hashes = tuned_scores("test", stage, keys, off, raw, receipt)
    payload = run.work_for(stage) / "temporal-test-neural.parquet"
    run.save_scores(keys.with_columns(pl.Series("score", neural)), payload)
    out = run.HERE / f"submission-graph{stage}-fullft-temporal.parquet"
    test = ev.build_test(payload, out, .5)
    if (test["rows"], test["feeds"], test["sha256"]) != (2_904_806, 28_595, ev.sha(Path(test["path"]))):
        raise ValueError("Test release has an unexpected size or digest")
    ev.write_report(out.with_suffix(".json"), dict(**test, adapted=hashes,
                    source_sha=receipt["sha256"], validation_sha=ev.sha(run.HERE / f"temporal-stage-{stage}.json")))
    print(test["path"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, choices=(200, 384, 512), required=True)
    parser.add_argument("--release", action="store_true")
    options = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    result = validate(options.stage)
    if options.release:
        build(options.stage, result)
