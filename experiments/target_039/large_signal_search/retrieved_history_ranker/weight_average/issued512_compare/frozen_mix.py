"""Select an arithmetic SWA512 / FT200 blend on nested chronology before external scoring."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import polars as pl

from .. import after_fullft as ref, collect, evaluate as study, forecast
from ... import evaluate as ev, seed_pool
from ...grouped_adaptation import evaluate as ft, progress, run
from ...grouped_adaptation.chronological_mix import compare as legacy
from ...transfer_audit import chronological

HERE = Path(__file__).resolve().parent
GRID = (0., .25, .5, .75, 1.)
SELECTION = HERE / "frozen-mix-selection.json"
VERDICT = HERE / "frozen-mix-validation.json"
FORMULA = "Float32((1-w) * Float64(SWA512 issued-scale score) + w * Float64(FT200 issued-scale score)); no additional standardization."


def read(path):
    return json.loads(path.read_text())


def fixed_mix(swa, tuned, w):
    if swa.dtype != np.float32 or tuned.dtype != np.float32 or swa.shape != tuned.shape or w not in GRID:
        raise ValueError("Unexpected arithmetic blend inputs")
    if not np.isfinite(swa).all() or not np.isfinite(tuned).all():
        raise ValueError("A model produced nonfinite scores")
    return ((1 - w) * swa.astype("f8") + w * tuned.astype("f8")).astype("f4")


def freeze_json(path, result):
    if path.exists():
        if read(path) != result:
            raise ValueError(f"Existing immutable receipt differs from recomputation: {path}")
        return
    with tempfile.NamedTemporaryFile(dir=HERE, mode="w", suffix=".json") as temp:
        json.dump(result, temp, indent=2, ensure_ascii=False, allow_nan=False)
        temp.write("\n")
        temp.flush()
        os.fsync(temp.fileno())
        os.link(temp.name, path)


def time_report(data, fit_ids):
    offsets = data["off"][:-1]
    ids, stamps = data["f"][offsets], data["t"][offsets]
    fit = np.isin(ids, fit_ids)
    if sum(fit) != 3769 or stamps[fit].max() >= stamps[data["cal"]].min():
        raise ValueError("Invalid nested fit chronology")
    result = {}
    for name, mask in (("inner_fit", fit), ("calibration", data["cal"]), ("early", data["early"]), ("late", data["late"])):
        first, last = (int(fun(stamps[mask])) for fun in (np.min, np.max))
        result[name] = dict(feeds=int(mask.sum()), rows=int(np.diff(data["off"])[mask].sum()),
                            unix=[first, last], utc=[datetime.fromtimestamp(t, timezone.utc).isoformat() for t in (first,last)])
    return result


def finalized_swa(keys, orig_off, select, baseline, off):
    result = read(collect.HERE/"progress-512.json")
    if result["selected"] != "mean" or result["weight"] != .5:
        raise ValueError("Different issued SWA512 recipe")
    raw = ref.read_forecasts(forecast.forecast_path("val",512), keys, result["validation_sha"])
    np.testing.assert_array_equal(np.diff(orig_off)[select[orig_off[:-1]]], np.diff(off))
    means = {k: x[select] for k,x in raw.items() if k.startswith("mean")}
    return ref.half(baseline, study.raw_model(means, "mean", "pool", off), off), result["validation_sha"]


def calibration():
    keys, y, off, parents = chronological.calibration_data()
    all_keys, all_off = seed_pool.canonical("val")
    with np.load(ev.DATA) as data, np.load(chronological.SCORES) as archive:
        selected = np.repeat(data["cal"], np.diff(all_off))
        fit_ids = np.unique(archive["feed_id"][archive["row_fold"] >= 0])
        chronology = time_report(data, fit_ids)
    if not all_keys.filter(pl.Series(selected)).cast(keys.schema).equals(keys):
        raise ValueError("Mismatch between calibration feeds and source scores")
    base = parents["chronological_refit"]
    swa, swasha = finalized_swa(all_keys, all_off, selected, base, off)
    scores, source = progress.endpoints("val", 200, all_keys)
    endpoints = {k: x[selected] for k,x in scores.items()}
    adapted, origins = ft.pooled("val", keys, "inner_temporal")
    old = read(legacy.HERE/"selection.json")
    if old["inputs"] != origins or source["sha256"] != old["source_sha"] or old["surrogate_sha"] != ev.sha(chronological.SCORES):
        raise ValueError("Nested graph-adaptation/surrogate provenance changed")
    meta = {}
    for seed in collect.SEEDS:
        card = read(run.WORK/"inner_temporal"/f"{seed}-val.json")
        if (card["source"] != source["config"]["sources"][str(seed)][-1] or card["fold"] != -2
                or card["fit_feeds"] != 3769 or card["held_feeds"] != 2524):
            raise ValueError("Unexpected fit cohort or source weights for FT200")
        meta[seed] = {k:card[k] for k in ("source", "fit_feeds", "held_feeds", "fit_sha", "held_sha", "weights_sha")}
    f, i = (keys[k].to_numpy() for k in ev.KEY)
    tuned = ref.half(base, ft.neural_score(endpoints, adapted, off, .5), off)
    judge = ev.official_scorer()
    curves, endpoint_metrics = [], []
    for w in GRID:
        scores = fixed_mix(swa, tuned, w)
        if w in (0, 1):
            np.testing.assert_array_equal(scores.view("u4"), (tuned if w else swa).view("u4"))
        evaluated = ev.assess(scores, f, i, y, judge)
        curves.append(evaluated["summary"]["ndcg"])
        if w in (0, 1):
            endpoint_metrics.append(evaluated["ndcg"])
    past = read(collect.HERE/"mean512-inner-length-diagnostic.json")
    if past["heldout_model_sha"] != origins or past["surrogate_sha"] != old["surrogate_sha"]:
        raise ValueError("Different nested diagnostic inputs")
    size = np.diff(off)
    for name, mask in (("1-50", size <= 50), ("51-119", (size >= 51) & (size <= 119)), ("120+",size >= 120)):
        prev = past["cells"][name]
        np.testing.assert_allclose([x[mask].mean() for x in endpoint_metrics], [prev["mean512"],prev["ft200_earlier_fit"]], rtol=0, atol=1e-12)
    legacy_ft_metric = old["cal_full_ndcg"][old["grid"].index(.5)]
    np.testing.assert_allclose(curves[-1], legacy_ft_metric, atol=1e-12, rtol=0)
    best = GRID[int(np.argmax(curves))]
    result = dict(weight=best, formula=FORMULA, grid=list(GRID), full_ndcg=curves, max_tie_policy="lowest FT share",
                  gate="strictly positive delta vs each of both parents on each of early and late",
                  scope="inner FT200 and common chronological parent trained on 3769 known earlier feeds; external FT200 is the 7533-feed release",
                  chronology=chronology, disjoint_known_buyers=True, calibration_targets_only=True, endpoints_bit_exact=True,
                  ft200_prior_share=.5, ft200_outer_share=.5, matched_legacy_ft_full_ndcg=legacy_ft_metric,
                  matched_swa_and_ft_all_three_length_cells=True, scores_sha256={
                      "swa512": hashlib.sha256(swa.tobytes()).hexdigest(), "inner_ft200": hashlib.sha256(tuned.tobytes()).hexdigest()},
                  provenance=dict(canonical=ev.DATA_SHA, surrogate=old["surrogate_sha"], source512=swasha,
                                  source200=source["sha256"], inner_ft_forecasts=origins, inner_ft_seeds={str(k):v for k,v in meta.items()},
                                  surrogate_export=ev.sha(chronological.SURROGATE), inner_diagnostic=ev.sha(collect.HERE/"mean512-inner-length-diagnostic.json"),
                                  inner_selection=ev.sha(legacy.HERE/"selection.json")))
    freeze_json(SELECTION, result)
    print("inner", best, curves, ev.sha(SELECTION), flush=True)
    return result


def validate():
    frozen = read(SELECTION)
    w = frozen["weight"]
    if (frozen["grid"] != list(GRID) or frozen["formula"] != FORMULA
            or w != GRID[np.argmax(frozen["full_ndcg"])]):
        raise ValueError("Invalid selection receipt")
    keys, offsets = seed_pool.canonical("val")
    with np.load(ev.DATA) as archive:
        data = dict(archive)
    parent = ev.parent_validation(data, read(ev.kernel.HERE/"submission.json"))
    tuned, group, keep, old = ref.fullft_external(keys, data, parent)
    held = np.r_[0, np.cumsum(np.diff(offsets)[group])]
    swa, swa_sha = finalized_swa(keys, offsets, keep, parent[keep], held)
    scores = fixed_mix(swa, tuned, w)
    prior = read(collect.HERE/"after-fullft-512.json")
    test = read(collect.HERE/"mean512-test-verified.json")["files_sha256"]
    issued_swa = read(collect.HERE/"progress-512.json")["release"]
    if (swa_sha != prior["raw_sha"] or swa_sha != test["val"] or issued_swa["sha256"] != test["submission"]
            or test["ft200"] != ref.ISSUED_FT or ev.sha(Path(issued_swa["path"])) != test["submission"]):
        raise ValueError("Different archived issued predictions")
    judge = ev.official_scorer()
    waves = {}
    for name in ("early", "late"):
        rows = np.repeat(data[name][group], np.diff(held))
        f, i, y = (data[key][keep][rows] for key in ("f","i","y"))
        outcomes = {k:ev.assess(arr[rows], f, i, y, judge) for k, arr in
                    (("swa512",swa), ("ft200",tuned), ("selected",scores))}
        ndcg = {k:out["summary"]["ndcg"] for k,out in outcomes.items()}
        np.testing.assert_allclose([ndcg["swa512"],ndcg["ft200"]],
                                   [prior["waves"][name]["candidate"], old["waves"][name]["candidate"]], rtol=0, atol=1e-12)
        comparisons = {}
        for model in ("swa512","ft200"):
            paired = ev.compare(outcomes["selected"], outcomes[model], y)
            comparisons[model] = {k:paired[k] for k in ("delta","top1_helped","top1_hurt","top1_changed","feeds_helped","feeds_hurt")}
        waves[name] = dict(feeds=int(data[name].sum()), candidates=int(rows.sum()), full_ndcg=ndcg, versus=comparisons)
    eligible = all(v["delta"] > 0 for wave in waves.values() for v in wave["versus"].values())
    result = dict(weight=w, selection_sha256=ev.sha(SELECTION), recipe=FORMULA, waves=waves,
                  strict_win_over_both_models_on_both_waves=eligible, external_tuned_fit_feeds=7533,
                  official_source200_sha256=old["source_file_sha"], source512_sha256=swa_sha,
                  ft200_forecasts=old["inputs"], issued_files_sha256={"swa512":test["submission"],"ft200":test["ft200"]},
                  test_status="eligible" if eligible else "ineligible; no new submission")
    freeze_json(VERDICT, result)
    print("validation", json.dumps(waves), "eligible",eligible, flush=True)
    return result


def release():
    result = validate()
    if not result["strict_win_over_both_models_on_both_waves"]:
        return
    sample = pl.read_parquet(ev.TEMPLATE)
    if ev.sha(ev.TEMPLATE) != read(collect.HERE/"mean512-test-verified.json")["files_sha256"]["template"]:
        raise ValueError("Wrong official test template")
    component = {}
    for k, path in (("swa512",collect.HERE/"submission-graph-mean-pool-512.parquet"),
                    ("ft200",run.HERE/"submission-graph200-fullft-temporal.parquet")):
        frame = pl.read_parquet(path)
        if (ev.sha(path) != result["issued_files_sha256"][k] or frame.schema != sample.schema
                or not frame.select(ev.KEY).equals(sample.select(ev.KEY))):
            raise ValueError(f"Different official order or issued file for {k}")
        component[k] = frame["score"].to_numpy()
    predicted = fixed_mix(component["swa512"],component["ft200"],result["weight"])
    path = HERE/"submission-swa512-ft200-frozen-mix.parquet"
    frame = sample.with_columns(pl.Series("score", predicted))
    keys, _ = seed_pool.canonical("test")
    seed_pool.publish(frame.sort(ev.KEY), path, "test", keys)
    actual = pl.read_parquet(path)
    if actual.schema != sample.schema or not actual.select(ev.KEY).equals(sample.select(ev.KEY)):
        raise ValueError("Written blend has unexpected test keys, order or schema")
    np.testing.assert_array_equal(predicted.view("u4"), actual["score"].to_numpy().view("u4"))
    freeze_json(HERE/"frozen-mix-test.json",dict(selection_sha256=ev.sha(SELECTION), validation_sha256=ev.sha(VERDICT),
                template_sha256=ev.sha(ev.TEMPLATE), inputs=result["issued_files_sha256"], output=str(path),
                sha256=ev.sha(path), rows=len(sample), all_score_bits_verified=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate","validate","release"))
    stage = parser.parse_args().stage
    {"calibrate":calibration, "validate":validate, "release":release}[stage]()
