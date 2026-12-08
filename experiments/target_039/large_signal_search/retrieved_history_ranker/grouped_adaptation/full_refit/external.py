"""Compare strict buyer OOF to the emitted chronological release on identical external feeds."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import polars as pl

from .. import evaluate as adaptation, partial_oof, roster, run
from ... import evaluate as ev, seed_pool
from ...weight_average import after_fullft as reference, collect, forecast


HERE = Path(__file__).resolve().parent


def compare(a, b, f, i, y, judge):
    alt, old = (ev.assess(s, f, i, y, judge) for s in (a, b))
    paired = ev.compare(alt, old, y)
    return dict(feeds=len(old["top"]), candidates=len(y), candidate=alt["summary"]["ndcg"], reference=old["summary"]["ndcg"],
                **{k:paired[k] for k in ("delta", "top1_helped", "top1_hurt", "top1_changed", "feeds_helped", "feeds_hurt")})


def scores():
    keys, off = seed_pool.canonical("val")
    with np.load(ev.DATA) as p:
        data = dict(p)
    parent = ev.parent_validation(data, json.loads((ev.kernel.HERE / "submission.json").read_text()))
    temporal, outer, selected, note = reference.fullft_external(keys, data, parent)
    raw = reference.read_forecasts(forecast.forecast_path("val", 200), keys, note["source_file_sha"])
    raw = {k:v[selected] for k,v in raw.items() if k.startswith("last")}
    outer_keys = keys.filter(pl.Series(selected))
    small = {k:data[k][selected] for k in ("f", "i", "y")}
    sizes = np.diff(off)[outer]
    small.update(early=data["early"][outer], late=data["late"][outer], off=np.r_[0, sizes.cumsum()])
    return data, keys, outer, selected, small, outer_keys, temporal, raw, parent[selected]


def run_comparison(partial):
    ready = partial_oof.ready()
    if not ready or (len(ready) != 5 and not partial):
        raise RuntimeError(f"Completed folds: {ready}; the primary comparison requires all five")
    data, keys, outer, selected, small, _, temporal, raw, parent = scores()
    registry = roster.load_roster()
    np.testing.assert_array_equal(registry.feed, data["f"][data["off"][:-1]])
    members = {s:ev.sha(collect.frame(s, 200)) for s in collect.SEEDS}
    inputs_sha = ev.sha(run.HERE / "inputs-val.json")
    combined = {s:np.full(len(keys), np.nan, "f4") for s in collect.SEEDS}
    proofs = {}
    for fold in ready:
        keep = np.repeat(registry.fold == fold, np.diff(data["off"]))
        held_keys = keys.filter(pl.Series(keep))
        proofs[fold] = {}
        for seed in collect.SEEDS:
            values, proofs[fold][seed] = partial_oof.held_forecast(
                fold, seed, registry, held_keys, len(held_keys), members[seed], inputs_sha)
            combined[seed][keep] = values
    covered = np.isin(registry.fold[outer], ready)
    off = small["off"]
    rows = np.repeat(covered, np.diff(off))
    sub = np.r_[0, np.diff(off)[covered].cumsum()]
    tuned = {s:vec[selected][rows] for s,vec in combined.items()}
    neural = adaptation.neural_score({k:v[rows] for k,v in raw.items()}, tuned, sub)
    candidate = reference.half(parent[rows], neural, sub)
    judge = ev.official_scorer()
    waves = {}
    for wave in ("early", "late"):
        check = np.repeat(small[wave][covered], np.diff(sub))
        cols = [small[k][rows][check] for k in ("f", "i", "y")]
        waves[wave] = compare(candidate[check], temporal[rows][check], *cols, judge)
    result = dict(folds_completed=ready, complete=len(ready)==5, temporal_release_sha=reference.ISSUED_FT,
                  roster_sha=ev.sha(roster.FILE), inputs=proofs, waves=waves,
                  comparison="Buyer-held OOF versus past-only FT, both scored on identical menus; OOF training includes other buyers on the evaluation day.")
    if result["complete"]:
        production = json.loads((run.HERE / "temporal.json").read_text())
        for w in waves:
            np.testing.assert_allclose(waves[w]["reference"], production["waves"][w]["candidate"], atol=1e-12, rtol=0)
        if (run.HERE / "oof.json").exists():
            oof = json.loads((run.HERE / "oof.json").read_text())
            for w in waves:
                np.testing.assert_allclose(waves[w]["candidate"], oof["waves"][w]["candidate"], atol=1e-12, rtol=0)
    ev.write_report(HERE / ("oof-vs-temporal.json" if result["complete"] else "partial-oof-vs-temporal.json"), result)
    print(json.dumps(dict(folds=ready, waves=waves), indent=2), flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--available", action="store_true")
    args.add_argument("--follow", action="store_true")
    opts = args.parse_args()
    if opts.follow:
        reported = ()
        card = HERE / "partial-oof-vs-temporal.json"
        if card.exists():
            reported = tuple(json.loads(card.read_text())["folds_completed"])
        while True:
            current = tuple(partial_oof.ready())
            if current and current != reported:
                run_comparison(True)
                reported = current
            if len(current) == 5:
                break
            time.sleep(30)
    else:
        run_comparison(opts.available)
