"""Evaluate the fixed position-loss intervention on the original candidate menus."""
import argparse
import fcntl
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import polars as pl
import torch

from . import capture
from .. import evaluate as ev, seed_pool, train
from ..collab_input import continue_graph as graph
from ..weight_average import collect, evaluate as study, forecast, stream
from ..weight_average.transport.check import validation_scores


ISSUED = "6aa75ab66ca63fda80141421630e49574da26c446095021bb53d87ac7d5ef429"
COLS = ["last42", "last666"]


def treatment_models(control_card):
    anchors = json.loads((capture.HERE / "start.json").read_text())
    finished = json.loads((capture.HERE / "finished.json").read_text())
    models, proof = {}, {}
    for seed in capture.SEEDS:
        folder = capture.WORK / f"branch-{seed}"
        provenance = json.loads((folder / "provenance.json").read_text())
        anchor, start_sha = stream.read(capture.WORK / f"start-{seed}-{capture.START}.pt")
        state, state_sha = stream.read(folder / "resume.pt")
        control, bundle_sha = stream.read(stream.bundle(seed, capture.END))
        if finished[str(seed)] != dict(index=capture.END, steps=state["steps"], weights_sha=state_sha,
                                       provenance_sha=ev.sha(folder / "provenance.json")):
            raise ValueError(f"The completed branch receipt does not certify these weights for {seed}")
        if (start_sha != anchors[str(seed)]["sha256"] or provenance["anchor_sha"] != start_sha or
                (provenance["seed"], provenance["start"], provenance["end"]) != (seed, capture.START, capture.END) or
                provenance["protocol_sha"] != ev.sha(capture.HERE / "protocol.md")):
            raise ValueError(f"Unexpected position-loss intervention origin or protocol for seed {seed}")
        if (anchor["index"] != capture.START or state["index"] != capture.END or control["index"] != capture.END or
                state["recipe"] != anchor["recipe"] or state["recipe"] != control["recipe"] or
                state["recipe"]["seed"] != seed or state["steps"] != control["steps"] or
                control["sources"] != control_card["config"]["sources"][str(seed)]):
            raise ValueError(f"The two training trajectories differ in recipe, horizon or optimizer steps for {seed}")
        original = torch.load(graph.job_for(seed) / "resume.pt", map_location="cpu", weights_only=True)
        records = state["records"]
        count = len(anchor["records"])
        if (original["index"] < capture.END or records[:count] != anchor["records"] or
                original["records"][:count] != anchor["records"] or
                len(records) - count != capture.END - capture.START or records[-1]["index"] != capture.END):
            raise ValueError(f"Different history before the loss intervention for {seed}")
        for row, matched in zip(records[count:], original["records"][count:len(records)], strict=True):
            if any(row[k] != matched[k] for k in ("index", "part", "steps", "visits", "candidates")):
                raise ValueError(f"Unmatched training inputs for seed {seed}, shard {row['index']}")
        model, _ = graph.load_source_graph(seed, 128, "cpu")
        if model.config.to_dict() != state["recipe"]["model_config"]:
            raise ValueError("Treatment graph ranker has a different input layout")
        model.load_state_dict(state["model"], strict=True)
        models[f"last{seed}"] = model.eval()
        proof[str(seed)] = dict(start=start_sha, treatment=state_sha, matched_window=bundle_sha,
                                steps=state["steps"], provenance=provenance)
    return models, proof


def read_archive(path, keys):
    card = json.loads(path.with_suffix(".json").read_text())
    if card["sha256"] != ev.sha(path):
        raise ValueError(f"Wrong forecast digest for {path}")
    frame = pl.read_parquet(path, columns=[*ev.KEY, *COLS])
    if not frame.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError(f"Forecasts for {path} have different candidate keys")
    if any(frame[k].dtype != pl.Float32 or not np.isfinite(frame[k].to_numpy()).all() for k in COLS):
        raise ValueError(f"Missing or non-float32 candidate scores in {path}")
    return {k:frame[k].to_numpy() for k in COLS}, card


def forecast_treatment(split, keys, models, proof):
    path = capture.WORK / f"treatment-{capture.END}-{split}.parquet"
    receipt = path.with_suffix(".json")
    config = dict(split=split, sources=proof, device="cpu", dtype="bf16", microbatch=64,
                  threads=torch.get_num_threads(), predict_source_sha=ev.sha(Path(forecast.__file__)))
    if not (receipt.exists() and path.exists()):
        bank = train.get_bank(split, "mmap", "cpu")
        rng = np.random.default_rng(99)
        tables = [forecast.predict_shard(split, int(part), models, bank, rng) for part in train.parts(split)]
        out = pl.concat(tables).sort(ev.KEY)
        if not out.select(ev.KEY).cast(keys.schema).equals(keys):
            raise ValueError("Treatment predictions did not cover the official menus")
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            partial = Path(tmp.name)
        try:
            out.write_parquet(partial)
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
        ev.write_report(receipt, dict(config=config, sha256=ev.sha(path)))
    scores, card = read_archive(path, keys)
    if card["config"] != config:
        raise ValueError("Cached forecasts used another source or numerical recipe")
    return scores, card["sha256"]


def compare_cell(results, mask, target):
    current = results["treatment"]
    row = dict(feeds=int(mask.sum()), ndcg={k:float(s["ndcg"][mask].mean()) for k,s in results.items()})
    for name in ("matched", "step200"):
        ref = results[name]
        delta = current["ndcg"][mask] - ref["ndcg"][mask]
        a, b = (s["top"][mask] for s in (current, ref))
        row["vs_" + name] = dict(delta=float(delta.mean()), top1_helped=int((target[a] > target[b]).sum()),
                                  top1_hurt=int((target[a] < target[b]).sum()), top1_changed=int((a != b).sum()),
                                  feeds_helped=int((delta > 1e-12).sum()), feeds_hurt=int((delta < -1e-12).sum()))
    return row


def measure(data, checkpoints, issued, parent):
    f, i, y, off = (data[k] for k in ("f", "i", "y", "off"))
    sizes = np.diff(off)
    windows = dict(all=np.ones(len(sizes), bool), cal=data["cal"], early=data["early"], late=data["late"],
                   outer=data["early"] | data["late"])
    lengths = {"1-50": sizes <= 50, "51-119": (sizes > 50) & (sizes < 120), "120+": sizes >= 120}
    pool = {name:study.raw_model(cols, "last", "pool", off) for name,cols in checkpoints.items()}
    parent_z = ev.standardized(parent, off)
    mixtures = {name:ev.mixture(parent, raw, parent_z, ev.standardized(raw, off), .5) for name,raw in pool.items()}
    np.testing.assert_array_equal(mixtures["step200"], issued)
    judge = ev.official_scorer()
    report = {}
    for kind, scores in (("source_only", pool), ("production", mixtures)):
        results = {name:ev.assess(raw, f, i, y, judge) for name,raw in scores.items()}
        report[kind] = {}
        for name, mask in windows.items():
            segment = compare_cell(results, mask, y)
            segment["by_length"] = {k:compare_cell(results, mask & sub, y) for k,sub in lengths.items()}
            report[kind][name] = segment
    report["eligible"] = all(report["production"][w][ref]["delta"] > 0.
                             for w in ("early", "late") for ref in ("vs_matched", "vs_step200"))
    return report


def historical_forward(keys, expected, card):
    models = {}
    for seed in capture.SEEDS:
        state, digest = stream.read(collect.frame(seed, 256))
        if digest != card["config"]["sources"][str(seed)][-1]:
            raise ValueError("Historical checkpoint differs from its forecast")
        model, _ = graph.load_source_graph(seed, 128, "cpu")
        model.load_state_dict(state["model"], strict=True)
        models[f"last{seed}"] = model.eval()
    actual = forecast.predict_shard("val", 0, models, train.get_bank("val", "mmap", "cpu"),
                                    np.random.default_rng(99)).sort(ev.KEY)
    known = keys.with_columns([pl.Series(k, v) for k,v in expected.items()])
    subset = known.join(actual.select(ev.KEY), on=ev.KEY, how="semi").sort(ev.KEY)
    if not actual.equals(subset):
        raise ValueError("Historical checkpoint forecasts do not exactly reproduce the CPU archive")
    return len(actual)


def run(identity=False):
    keys, _ = seed_pool.canonical("val")
    with np.load(ev.DATA) as packed:
        data = dict(packed)
    issued, _, validation = validation_scores(data)
    if ev.sha(collect.HERE / "submission-graph-pool-200.parquet") != ISSUED:
        raise ValueError("The issued step-200 release changed")
    parent = ev.parent_validation(data, json.loads((ev.kernel.HERE / "submission.json").read_text()))
    old, old_card = read_archive(forecast.forecast_path("val", 200), keys)
    if old_card["sha256"] != validation["input_sha"]:
        raise ValueError("Wrong step-200 validation forecast")
    matched_end = 256 if identity else capture.END
    matched, control_card = read_archive(forecast.forecast_path("val", matched_end), keys)
    config = control_card["config"]
    if (config["window_end"], config["split"], config["device"], config["dtype"], config["microbatch"], config["threads"]) != (
            matched_end, "val", "cpu", "bf16", 64, torch.get_num_threads()):
        raise ValueError("The matching forecast uses another horizon or inference setup")
    if identity:
        treatment, treatment_sha = matched, control_card["sha256"]
    else:
        models, proof = treatment_models(control_card)
        treatment, treatment_sha = forecast_treatment("val", keys, models, proof)
    scores = measure(data, dict(step200=old, matched=matched, treatment=treatment), issued, parent)
    for w in ev.GROUPS:
        np.testing.assert_allclose(scores["production"][w]["ndcg"]["step200"],
                                   validation["waves"][w]["scores"]["lastpool"], rtol=0, atol=1e-12)
    if identity:
        for mode in ("source_only", "production"):
            for window in scores[mode].values():
                for cell in (window, *window["by_length"].values()):
                    if any(cell["vs_matched"].values()):
                        raise AssertionError("Identical historical forecasts produced a difference")
        recorded = json.loads((collect.HERE / "standalone-256.json").read_text())["ndcg"]["lastpool"]
        np.testing.assert_allclose(scores["source_only"]["all"]["ndcg"]["treatment"], recorded, rtol=0, atol=1e-12)
        n = historical_forward(keys, matched, control_card)
        ev.write_report(capture.HERE / "evaluator-identity.json",
                        dict(matched=matched_end, source_only_all=recorded, paired_delta_max=0.,
                             windows=5, length_strata=3, candidate_rows=len(keys), real_cpu_forward_rows=n,
                             bitwise_source_logits_both_seeds=True, eligible=scores["eligible"]))
        return
    scores.update(issued_sha=ISSUED, prior_parent_sha=ev.PARENT_SHA, graph_share=.5, sources=proof,
                  matched_val_sha=control_card["sha256"], treatment_val_sha=treatment_sha,
                  step200_val_sha=old_card["sha256"], official_val_sha=ev.DATA_SHA,
                  all_production_scope="Includes earlier feeds used to fit the historical parent; external windows are the release gate.")
    result_path = capture.HERE / "validation.json"
    ev.write_report(result_path, scores)
    print({w:scores["production"][w]["ndcg"] for w in ev.GROUPS}, "eligible", scores["eligible"], flush=True)
    if scores["eligible"]:
        keys, off = seed_pool.canonical("test")
        treatment, test_sha = forecast_treatment("test", keys, models, proof)
        pred = study.raw_model(treatment, "last", "pool", off)
        payload = capture.WORK / "weighted-pool-test.parquet"
        keys.with_columns(pl.Series("score", pred)).write_parquet(payload)
        release = ev.build_test(payload, capture.HERE / "submission-loss-weighted-384.parquet", .5)
        release.update(validation_sha=ev.sha(result_path), test_forecast_sha=test_sha, public=None)
        ev.write_report(capture.HERE / "submission.json", release)
        print(release["path"], release["sha256"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-identity", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    capture.WORK.mkdir(exist_ok=True, parents=True)
    with (capture.WORK / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args.check_identity)
