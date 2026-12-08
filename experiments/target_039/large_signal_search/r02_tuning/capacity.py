"""Quantify exactly how much label-informed routing among the frozen runs could return."""

import argparse
import json
import numpy as np
import polars as pl
from ..choice_expert.evaluate import FIT_END, TUNE_END, R02, ranked_metrics
from ..organic_choices.evaluate import baselines
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import HERE as COV, apply
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-end-to-end-tuning-study")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--gpu", action="store_true")
    args = cli.parse_args()
    raw, _, _, bases, _ = baselines()
    keys, old, new = arrays("val")
    k = ["feed_id", "item_id"]
    assert keys.cast(raw.select(k).schema).equals(raw.select(k))
    f, i, y, t = (
        raw[j].to_numpy() for j in ("feed_id", "item_id", "target", "timestamp")
    )
    b = apply(
        bases["choice_release"],
        old,
        new,
        f,
        json.loads((COV / "submission.json").read_text())["calibration"],
    )
    h = t > FIT_END
    arc = pl.read_parquet(R02 / "seed-666/validation_predictions.parquet").sort(k)
    assert (
        arc.select(*k, "target")
        .cast(raw.select(*k, "target").schema)
        .equals(raw.filter(pl.Series(h)).select(*k, "target"))
    )
    ref = np.empty(len(b), "f4")
    ref[h] = arc["score"].to_numpy()
    search = json.loads((HERE / "search.json").read_text())
    preds = {
        tag: np.load(
            WORK / "gpu" / f"fixedcpu-{num}.npy"
            if args.gpu
            else WORK / f"pred-{num}.npy"
        )
        for tag, num in [("control", 0), ("challenger", search["finalist"])]
    }
    additional = WORK / "pred-archive-schedule.npy"
    if additional.exists():
        preds["archive_schedule"] = np.load(additional)
    out = {}
    for wave, sel in [("early", h & (t <= TUNE_END)), ("late", t > TUNE_END)]:
        ff, ii, yy, bb, rr = f[sel], i[sel], y[sel], b[sel], ref[sel]
        nd = ranked_metrics(bb, ff, ii, yy)[0]
        canonical = np.lexsort((ii, rr, ff))
        ors = {}
        direct = {}
        for arm, p in preds.items():
            desired = np.lexsort((ii, p[sel], ff))
            mapped = np.empty_like(rr)
            mapped[desired] = rr[canonical]
            s = (bb.astype("f8") + (mapped - rr) / 3.0).astype("f4")
            ons = ranked_metrics(s, ff, ii, yy)[0]
            d = ons - nd
            ors[arm] = ons
            direct[arm] = dict(
                mean=float(d.mean()),
                ideal_gate=float(np.maximum(d, 0.0).mean()),
                higher=int((d > 0).sum()),
                lower=int((d < 0).sum()),
                unchanged=int((d == 0).sum()),
            )
        out[wave] = dict(
            feeds=len(nd),
            reference=float(nd.mean()),
            arms=direct,
            ideal_choice_among_all_available=float(
                (np.maximum.reduce([nd, *ors.values()]) - nd).mean()
            ),
        )
    (HERE / ("gpu-capacity.json" if args.gpu else "capacity.json")).write_text(
        json.dumps(out, indent=2) + "\n"
    )
    print(out)


if __name__ == "__main__":
    main()
