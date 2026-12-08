"""Recreate the 42/128 graph release on CPU using the weight frozen by its validation report."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from .. import continue_graph as graph
from ... import evaluate as ev, train
from . import compare as direct

HERE = Path(__file__).resolve().parent
NAME = "cross-buyer-graph42-cpu"
STEP = 128
SEED = 42
WEIGHT = 0.5
OUT = HERE.parent / "submission-cross-buyer-graph42-128.parquet"


def original():
    path = HERE.parent / f"{direct.tag(str(SEED), STEP)}-metrics.json"
    report = json.loads(path.read_text())
    if (report["selected_weight"] != WEIGHT or report["parent_sha256"] != ev.PARENT_SHA
            or report["validation_sha256"] != ev.DATA_SHA):
        raise ValueError("Frozen score recipe differs from the original report")
    return report


def forecast_path(split):
    return train.PRED / f"{NAME}-{STEP}-{split}.parquet"


def predict(split):
    report = original()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    model, fingerprint = graph.load_source_graph(SEED, STEP, "cpu")
    if fingerprint != report["graph_provenance"]["source_sha"]:
        raise ValueError("Different checkpoint at inference and original validation")
    output = forecast_path(split)
    receipt = HERE / f"cpu-42-128-{split}-forecast.json"
    if output.exists() and receipt.exists():
        known = json.loads(receipt.read_text())
        if known["source_sha"] == fingerprint and known["forecast_sha"] == ev.sha(output):
            print("Verified prior forecast", split, flush=True)
            return
        raise ValueError("Existing CPU scores differ from their receipt")
    bank = train.get_bank(split, "mmap", "cpu")
    train.predict(model, split, bank, NAME, STEP, SimpleNamespace(microbatch=64, device="cpu"),
                  converter_for=graph.converter_for)
    ev.write_report(receipt, dict(split=split, source_sha=fingerprint, forecast_sha=ev.sha(output),
                                  device="cpu", microbatch=64, torch_threads=3, torch_version=str(torch.__version__)))


def checked_forecast(split, expected_sha):
    receipt = json.loads((HERE / f"cpu-42-128-{split}-forecast.json").read_text())
    path = forecast_path(split)
    if (receipt["source_sha"] != expected_sha or receipt["forecast_sha"] != ev.sha(path)
            or receipt["device"] != "cpu" or receipt["microbatch"] != 64 or receipt["split"] != split):
        raise ValueError(f"Incorrect {split} CPU inference provenance")
    return path, receipt


def validate():
    original_report = original()
    source_sha = original_report["graph_provenance"]["source_sha"]
    val_path, record = checked_forecast("val", source_sha)
    if ev.sha(ev.DATA) != ev.DATA_SHA:
        raise ValueError("Official validation roster changed")
    with np.load(ev.DATA) as packed:
        data = dict(packed)
    ev.validate_groups(data)
    keys = pl.DataFrame(dict(feed_id=data["f"],item_id=data["i"]))
    offsets = data["off"]
    masks = {k: np.repeat(data[k], np.diff(offsets)) for k in ev.GROUPS}
    parent = ev.parent_validation(data, json.loads((ev.kernel.HERE / "submission.json").read_text()))
    parent_z = ev.standardized(parent, offsets)
    baseline, baseline_report = direct.load_release(direct.BASE_MODEL, direct.BASE_STEP, keys, parent, parent_z, offsets)
    raw = ev.keyed_scores(val_path, keys)
    selected = ev.mixture(parent, raw, parent_z, ev.standardized(raw, offsets), WEIGHT)
    judge = ev.official_scorer()
    ref = direct.score_waves(baseline, baseline_report, masks, data, judge)
    current = direct.score_waves(selected, None, masks, data, judge)
    waves = {}
    for wave, mask in masks.items():
        paired = direct.compare(current[wave], ref[wave], data["y"][mask])
        parent_ndcg = baseline_report["waves"][wave]["parent_ndcg"]
        waves[wave] = dict(vs_issued=paired, parent_ndcg=parent_ndcg, delta_vs_parent=paired["ndcg"]-parent_ndcg,
                           delta_vs_original_gpu=paired["ndcg"]-original_report["waves"][wave]["selected_ndcg"])
    allowed = all(waves[wave]["vs_issued"]["delta"] > 0 for wave in ("early","late"))
    result = dict(validation=record, validation_data_sha=ev.DATA_SHA, weight=WEIGHT, chosen_on="original GPU cal",
                  baseline=direct.tag(direct.BASE_MODEL,direct.BASE_STEP), baseline_test_sha256=direct.BASE_FILE_SHA,
                  parent_sha256=ev.PARENT_SHA, comparison="same complete official slates", waves=waves, eligible=allowed)
    ev.write_report(HERE / "cpu-42-128-validation.json", result)
    print("Validated", {w: r["vs_issued"]["delta"] for w,r in waves.items()}, flush=True)
    return result


def release():
    result = validate()
    if not result["eligible"]:
        raise ValueError("The fixed CPU blend did not improve both external windows over the issued 666/80")
    test, receipt = checked_forecast("test", result["validation"]["source_sha"])
    if receipt["torch_version"] != result["validation"]["torch_version"]:
        raise ValueError("Val and test inference used different PyTorch releases")
    built = ev.build_test(test, OUT, WEIGHT)
    built.update(validation_report_sha256=ev.sha(HERE / "cpu-42-128-validation.json"), source_sha=receipt["source_sha"],
                 val_prediction_sha=result["validation"]["forecast_sha"], weight=WEIGHT, public=None)
    ev.write_report(HERE / "cpu-42-128-submission.json", built)
    print(json.dumps(built, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("val","test","validate","release"))
    stage = parser.parse_args().stage
    if stage in ("val","test"):
        predict(stage)
    elif stage == "validate":
        validate()
    else:
        release()
