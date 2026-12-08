"""Measure the fixed fine-tuned graph pool against the exact step-200 submission."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from . import run
from .. import evaluate as ev, seed_pool
from ..weight_average import collect, evaluate as study, forecast
from ..weight_average.transport.check import validation_scores


def pooled(split, keys, mode, stage=200, origin="last"):
    columns = {}
    paths = {}
    for seed in collect.SEEDS:
        frames = []
        names = [f"fold{k}" for k in range(5)] if mode == "oof" else [mode]
        if mode not in ("oof", "temporal", "inner_temporal"):
            raise ValueError("Unknown adaptation roster")
        for name in names:
            path = run.work_for(stage,origin) / name / f"{seed}-{split}.parquet"
            meta = json.loads(path.with_suffix(".json").read_text())
            if (meta["sha"] != ev.sha(path) or meta["weights_sha"] != ev.sha(path.parent/f"adapted-{seed}.pt")
                    or meta["source_stage"] != stage or meta["seed"] != seed or meta["split"] != split
                    or meta.get("source_origin","last") != origin):
                raise ValueError("Input data or weights have changed")
            frames.append(pl.read_parquet(path))
            paths[str(path)] = meta["sha"]
        if mode == "oof" and split == "test":
            parts = [frame.sort(ev.KEY) for frame in frames]
            if any(not part.select(ev.KEY).equals(parts[0].select(ev.KEY)) for part in parts):
                raise ValueError("OOF checkpoints scored different test candidates")
            frame = parts[0].with_columns(pl.Series("score", np.mean([p["score"].to_numpy() for p in parts], axis=0)))
        else:
            frame = pl.concat(frames).sort(ev.KEY)
        if not frame.select(ev.KEY).cast(keys.schema).equals(keys):
            raise ValueError("FT predicted a different candidate set or a duplicate")
        columns[seed] = frame["score"].to_numpy()
    return columns, paths


def neural_score(raw, tuned, off, ft_share=.5):
    sources = study.raw_model(raw, "last", "pool", off)
    adjusted = ((ev.standardized(tuned[42], off) + ev.standardized(tuned[666], off)) * .5).astype("f4")
    return ev.mixture(sources, adjusted, ev.standardized(sources, off), ev.standardized(adjusted, off), ft_share)


def score(mode):
    keys, all_off = seed_pool.canonical("val")
    with np.load(ev.DATA) as packed:
        data = dict(packed)
    ev.validate_groups(data)
    incumbent, _, report = validation_scores(data)
    source_path = forecast.forecast_path("val", 200)
    raw = pl.read_parquet(source_path)
    if ev.sha(source_path) != report["input_sha"] or not raw.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError("Wrong source prediction table")
    group = data["early"] | data["late"] if mode == "temporal" else np.ones(len(all_off)-1, bool)
    keep = np.repeat(group, np.diff(all_off))
    keys = keys.filter(pl.Series(keep))
    sizes = np.diff(all_off)[group]
    off = np.r_[0, np.cumsum(sizes)]
    tuned, inputs = pooled("val", keys, mode)
    base = ev.parent_validation(data, json.loads((ev.kernel.HERE / "submission.json").read_text()))[keep]
    frozen = {k:raw[k].to_numpy()[keep] for k in ("last42", "last666")}
    neural = neural_score(frozen, tuned, off)
    mixed = ev.mixture(base, neural, ev.standardized(base, off), ev.standardized(neural, off), .5)
    judge = ev.official_scorer()
    waves = {}
    for w in (("early", "late") if mode == "temporal" else ("cal", "early", "late")):
        mask = np.repeat(data[w][group], sizes)
        f, i, y = (data[k][keep][mask] for k in ("f", "i", "y"))
        delta = {}
        prev, now = (ev.assess(values[mask], f, i, y, judge) for values in (incumbent[keep], mixed))
        np.testing.assert_allclose(prev["summary"]["ndcg"], report["waves"][w]["scores"]["lastpool"], rtol=0, atol=1e-12)
        delta.update(ev.compare(now, prev, y))
        waves[w] = dict(issued=prev["summary"]["ndcg"], candidate=now["summary"]["ndcg"], **delta)
    result = dict(mode=mode, source_file_sha=report["input_sha"], reference_submission_sha=run.ISSUED,
                  inputs=inputs, graph_side_ft_share=.5, outer_parent_share=.5, waves=waves,
                  eligible=all(waves[w]["delta"] > 0 for w in ("early","late")), public=None)
    if mode == "oof":
        ground_truth = (data["f"], data["i"], data["y"], judge)
        result["all_official_source_only"] = ev.assess(study.raw_model(frozen, "last", "pool", off), *ground_truth)["summary"]["ndcg"]
        result["all_official_source_and_oof"] = ev.assess(neural, *ground_truth)["summary"]["ndcg"]
    ev.write_report(run.HERE / f"{mode}.json", result)
    print(mode, {w:(v["candidate"], v["delta"]) for w,v in waves.items()}, flush=True)
    return result


def build(mode, result):
    if not result["eligible"]:
        return
    if mode == "oof":
        temporal = run.HERE / "temporal.json"
        if not temporal.exists() or not json.loads(temporal.read_text())["eligible"]:
            raise ValueError("An OOF release also requires positive chronological transfer on both waves")
    keys, off = seed_pool.canonical("test")
    tuned, inputs = pooled("test", keys, mode)
    path = collect.WORK / "200-test-lastpool.parquet"
    raw = pl.read_parquet(path)
    if ev.sha(path) != json.loads((collect.HERE / "endpoint-200.json").read_text())["test_forecast_sha"]:
        raise ValueError("Unexpected test source for the issued 200 graph")
    if not raw.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError("Test keys changed")
    scores = neural_score({k:raw[k].to_numpy() for k in ("last42", "last666")}, tuned, off)
    payload = run.WORK / f"{mode}-test-neural.parquet"
    run.save_scores(keys.with_columns(pl.Series("score", scores)), payload)
    receipt = ev.build_test(payload, run.HERE / f"submission-graph200-fullft-{mode}.parquet", .5)
    ev.write_report(run.HERE / f"{mode}-submission.json", dict(**receipt, inputs=inputs,
                    validation_sha=ev.sha(run.HERE / f"{mode}.json"), public=None))
    print(receipt["path"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("temporal", "oof"), required=True)
    p.add_argument("--release", action="store_true")
    args = p.parse_args()
    result = score(args.mode)
    if args.release:
        build(args.mode, result)
