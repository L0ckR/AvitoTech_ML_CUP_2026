"""One fixed graph blend across training time; evaluate against the actual step-200 release."""
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from .. import collect, evaluate as study, forecast
from ..transport.check import validation_scores
from ... import evaluate as ev, seed_pool, train


HERE = Path(__file__).resolve().parent
ISSUED = "6aa75ab66ca63fda80141421630e49574da26c446095021bb53d87ac7d5ef429"


def archive(path, keys, columns, expected):
    card = json.loads(path.with_suffix(".json").read_text())
    if ev.sha(path) != expected or card["sha256"] != expected:
        raise ValueError(f"Changed forecast archive {path}")
    frame = pl.read_parquet(path, columns=[*ev.KEY, *columns])
    if not frame.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError(f"Different candidate coordinates in {path}")
    values = {name: frame[name].to_numpy() for name in columns}
    if not all(x.dtype == np.float32 and np.isfinite(x).all() for x in values.values()):
        raise ValueError(f"Invalid logits in {path}")
    return values, card


def time_pool(first, second, offsets):
    endpoint = study.raw_model(first, "last", "pool", offsets)
    window = study.raw_model(second, "mean", "pool", offsets)
    joined = ((ev.standardized(endpoint, offsets) + ev.standardized(window, offsets)) * .5).astype("f4")
    return endpoint, window, joined


def validate():
    with np.load(ev.DATA) as cache:
        data = dict(cache)
    if ev.sha(ev.DATA) != ev.DATA_SHA or ev.sha(collect.HERE / "submission-graph-pool-200.parquet") != ISSUED:
        raise ValueError("Control file or evaluation data changed")
    ev.validate_groups(data)
    keys, off = seed_pool.canonical("val")
    issued, _, receipt = validation_scores(data)
    parent = ev.parent_validation(data, json.loads((ev.kernel.HERE / "submission.json").read_text()))
    hashes = {str(n):json.loads((collect.HERE / f"results-{n}.json").read_text())["input_sha"] for n in (200, 256)}
    first, _ = archive(forecast.forecast_path("val", 200), keys, ["last42", "last666"], hashes["200"])
    second, _ = archive(forecast.forecast_path("val", 256), keys, ["mean42", "mean666"], hashes["256"])
    endpoint, window, joined = time_pool(first, second, off)
    mix = ev.mixture(parent, joined, ev.standardized(parent, off), ev.standardized(joined, off), .5)
    judge = ev.official_scorer()
    all_scores = {}
    for name, values in (("last200", endpoint), ("mean225_256", window), ("time_pool", joined)):
        all_scores[name] = ev.assess(values, data["f"], data["i"], data["y"], judge)["summary"]["ndcg"]
    waves = {}
    for name in ev.GROUPS:
        mask = np.repeat(data[name], np.diff(off))
        f, i, y = (data[k][mask] for k in ("f", "i", "y"))
        old, new = (ev.assess(x[mask], f, i, y, judge) for x in (issued, mix))
        base, score = (v["summary"]["ndcg"] for v in (old, new))
        np.testing.assert_allclose(base, receipt["waves"][name]["scores"]["lastpool"], atol=1e-12, rtol=0)
        paired = ev.compare(new, old, y)
        waves[name] = dict(feeds=int(data[name].sum()), issued=base, candidate=score, **{
            k:paired[k] for k in ("delta", "top1_helped", "top1_hurt", "top1_changed", "feeds_helped", "feeds_hurt")})
    result = dict(issued_sha=ISSUED, val_archive_sha=hashes, parent_sha=ev.PARENT_SHA,
                  endpoint200_share_within_graph=.5, graph_share_in_release=.5,
                  all_val_feeds=len(off)-1, standalone=all_scores, waves=waves,
                  eligible=all(v["delta"] > 0 for v in waves.values()))
    ev.write_report(HERE / "validation.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def release(validation):
    if not validation["eligible"]:
        return
    keys, off = seed_pool.canonical("test")
    ref = json.loads((collect.HERE / "endpoint-200.json").read_text())
    first, _ = archive(collect.WORK / "200-test-lastpool.parquet", keys, ["last42", "last666"], ref["test_forecast_sha"])
    recorded = json.loads((collect.HERE / "submission-256.json").read_text())
    second, existing = archive(forecast.forecast_path("test", 256), keys, ["mean42"], recorded["test_forecast_sha"])
    source256 = json.loads(forecast.forecast_path("val", 256).with_suffix(".json").read_text())["config"]["sources"]
    if existing["config"]["sources"]["42"] != source256["42"] or existing["config"]["models"] != ["mean42"]:
        raise ValueError("The test archive does not contain the correct seed-42 weight average")
    _, model, origins = forecast.parameters(666, 256)
    if origins != source256["666"]:
        raise ValueError("The seed-666 weight average differs from its validation trajectory")
    bank, rng = train.get_bank("test", "mmap", "cpu"), np.random.default_rng(99)
    parts = [forecast.predict_shard("test", int(k), {"mean666":model}, bank, rng) for k in train.parts("test")]
    frame = pl.concat(parts).sort(ev.KEY)
    if not frame.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError("Test forecast keys differ from the official template")
    second["mean666"] = frame["mean666"].to_numpy()
    _, _, score = time_pool(first, second, off)
    path = collect.WORK / "time-pool-200-225-256-test.parquet"
    keys.with_columns(pl.Series("score", score)).write_parquet(path)
    receipt = ev.build_test(path, HERE / "submission-graph-time-pool-200-225-256.parquet", .5)
    receipt.update(validation_sha=ev.sha(HERE / "validation.json"), reference_sha=ISSUED,
                   mean42_forecast_sha=existing["sha256"], endpoint200_forecast_sha=ref["test_forecast_sha"],
                   mean666_checkpoints=origins, threads=torch.get_num_threads(), public=None)
    ev.write_report(HERE / "submission.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    release(validate())
