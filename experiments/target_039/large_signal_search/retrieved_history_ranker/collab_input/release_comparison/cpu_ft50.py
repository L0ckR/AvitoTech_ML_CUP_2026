"""Fixed CPU graph FT50 on the protected early 5,006 val feeds, relative to the issued 42/128."""
import argparse
import fcntl
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from .. import continue_graph as graph
from ... import adapt, evaluate as ev, train
from . import compare as direct, cpu_release as cpu

HERE = Path(__file__).resolve().parent
JOB = train.WORK / "collab_input" / "graph42-128-ft50-cpu"
ISSUED_SHA = "01e46aefdfe3ac9a4b08f47def1eba6e22f50cd6148530d917e4248aebee1c8c"
SOURCE_SHA = "16cdbc094a37016238d80d09754d8ce0935aad4cbba1a9a28a607a7f0190b972"
CHECKPOINT = JOB / "adapted.pt"
REPORT = HERE / "cpu-ft50-42-128-validation.json"
WEIGHT = 0.5
ARGS = SimpleNamespace(device="cpu", microbatch=64)


def verify_issued():
    record = json.loads((HERE / "cpu-42-128-submission.json").read_text())
    if (record["sha256"] != ISSUED_SHA or ev.sha(cpu.OUT) != ISSUED_SHA or record["weight"] != WEIGHT
            or record["source_sha"] != SOURCE_SHA or record["parent_sha256"] != ev.PARENT_SHA
            or record["validation_report_sha256"] != ev.sha(HERE / "cpu-42-128-validation.json")):
        raise ValueError("Issued CPU baseline changed")
    return record


def run_forecast(split):
    issued = verify_issued()
    source, _ = cpu.checked_forecast(split, SOURCE_SHA)
    expected = issued["val_prediction_sha"] if split == "val" else issued["model_sha256"]
    if ev.sha(source) != expected:
        raise ValueError("Source scores do not reproduce the issued CPU variant")
    model, fingerprint = graph.load_source_graph(cpu.SEED, cpu.STEP, "cpu")
    if fingerprint != SOURCE_SHA:
        raise ValueError("Unexpected train-only graph checkpoint")
    roster, fit_sha = adapt.fit_roster()
    bank = train.get_bank(split, "mmap", "cpu")
    if not CHECKPOINT.exists():
        if split != "val":
            raise ValueError("An evaluated adaptation must exist before test inference")
        fit = adapt.finetune(model, roster, bank, ARGS, converter_for=graph.converter_for)
        graph.save(CHECKPOINT, dict(model=model.state_dict(), fit_sha=fit_sha, source_sha=SOURCE_SHA, training=fit))
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if (saved["fit_sha"] != fit_sha or saved["source_sha"] != SOURCE_SHA
            or [r["feeds"] for r in saved["training"]["epochs"]] != [5006]*4
            or [r["steps"] for r in saved["training"]["epochs"]] != [79,158,237,316]):
        raise ValueError("Unexpected adaptation roster or optimization trajectory")
    model.load_state_dict(saved["model"], strict=True)
    ft_name = "cross-buyer-graph42-ftonly-cpu"
    ft_file = train.PRED / f"{ft_name}-{cpu.STEP}-{split}.parquet"
    blend = JOB / f"ft50-{split}.parquet"
    receipt = HERE / f"cpu-ft50-42-128-{split}-forecast.json"
    info = dict(source_sha=SOURCE_SHA, adapted_sha=ev.sha(CHECKPOINT), source_prediction_sha=ev.sha(source),
                fit_feed_sha=fit_sha, effective_batch=adapt.BATCH, lr=adapt.LR, decay=adapt.DECAY, ema=adapt.EMA,
                source_share=WEIGHT, adapter_share=WEIGHT, torch_threads=torch.get_num_threads(),
                torch_version=str(torch.__version__), microbatch=ARGS.microbatch, training=saved["training"]["epochs"])
    if not (ft_file.is_file() and blend.is_file() and receipt.is_file()):
        train.predict(model, split, bank, ft_name, cpu.STEP, ARGS, converter_for=graph.converter_for)
        adapt.half_mix(source, ft_file, blend, split)
        ev.write_report(receipt, dict(**info, ft_prediction_sha=ev.sha(ft_file), ft50_prediction_sha=ev.sha(blend)))
    if json.loads(receipt.read_text()) != dict(**info, ft_prediction_sha=ev.sha(ft_file), ft50_prediction_sha=ev.sha(blend)):
        raise ValueError("Frozen adaptation output differs from its receipt")
    return blend


def validate():
    issued = verify_issued()
    cpu_val, _ = cpu.checked_forecast("val", SOURCE_SHA)
    previous = json.loads((HERE / "cpu-42-128-validation.json").read_text())
    blend = JOB / "ft50-val.parquet"
    proof = json.loads((HERE / "cpu-ft50-42-128-val-forecast.json").read_text())
    if (ev.sha(blend) != proof["ft50_prediction_sha"] or ev.sha(cpu_val) != issued["val_prediction_sha"]
            or proof["source_prediction_sha"] != issued["val_prediction_sha"] or ev.sha(CHECKPOINT) != proof["adapted_sha"]
            or ev.sha(ev.DATA) != ev.DATA_SHA):
        raise ValueError("Validation data or candidate forecast differs from the protected fit")
    with np.load(ev.DATA) as packed:
        d = dict(packed)
    ev.validate_groups(d)
    keys = pl.DataFrame(dict(feed_id=d["f"], item_id=d["i"]))
    old, ft50 = (ev.keyed_scores(path, keys) for path in (cpu_val, blend))
    off = d["off"]
    parent = ev.parent_validation(d, json.loads((ev.kernel.HERE / "submission.json").read_text()))
    parent_z = ev.standardized(parent, off)
    reference = ev.mixture(parent, old, parent_z, ev.standardized(old, off), WEIGHT)
    candidate = ev.mixture(parent, ft50, parent_z, ev.standardized(ft50, off), WEIGHT)
    masks = {name:np.repeat(d[name], np.diff(off)) for name in ev.GROUPS}
    judge = ev.official_scorer()
    before = direct.score_waves(reference, None, masks, d, judge)
    after = direct.score_waves(candidate, None, masks, d, judge)
    waves = {}
    for name, mask in masks.items():
        row = direct.compare(after[name], before[name], d["y"][mask])
        np.testing.assert_allclose(row["base_ndcg"], previous["waves"][name]["vs_issued"]["ndcg"], atol=1e-12, rtol=0)
        waves[name] = row
    approved = all(waves[w]["delta"] > 0 for w in ("early","late"))
    result = dict(baseline_sha256=ISSUED_SHA, parent_sha256=ev.PARENT_SHA, data_sha256=ev.DATA_SHA,
                  validation_forecast_sha=proof["ft50_prediction_sha"], source_sha=SOURCE_SHA,
                  adapted_sha=proof["adapted_sha"], fit_feed_sha=proof["fit_feed_sha"], epochs=4,
                  fit_feeds=5006, source_fraction=WEIGHT, outer_parent_fraction=WEIGHT,
                  weights_fixed_before_scoring=True, waves=waves, eligible=approved)
    ev.write_report(REPORT, result)
    print("FT50 vs issued CPU 42/128", {k: (v["ndcg"], v["delta"]) for k,v in waves.items()}, flush=True)
    return result


def release():
    result = validate()
    if not result["eligible"]:
        print("At least one external delta failed to clear zero.", flush=True)
        return
    test = run_forecast("test")
    proof = json.loads((HERE / "cpu-ft50-42-128-test-forecast.json").read_text())
    for key in ("source_sha","adapted_sha","fit_feed_sha"):
        if proof[key] != result[key]:
            raise ValueError(f"Test and validation disagree on {key}")
    out = HERE.parent / "submission-cross-buyer-graph42-128-ft50.parquet"
    built = ev.build_test(test, out, WEIGHT)
    built.update(validation_report_sha=ev.sha(REPORT), source_sha=SOURCE_SHA, adapted_sha=proof["adapted_sha"],
                 baseline_sha256=ISSUED_SHA, source_fraction=WEIGHT, outer_parent_fraction=WEIGHT, public=None)
    ev.write_report(HERE / "cpu-ft50-42-128-submission.json", built)
    print(json.dumps(built, indent=2), flush=True)


def main(stage):
    JOB.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(adapt.SEED)
    with (JOB / "experiment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if stage == "fit-val":
            run_forecast("val")
        elif stage == "validate":
            validate()
        else:
            release()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("fit-val","validate","release"))
    main(cli.parse_args().stage)
