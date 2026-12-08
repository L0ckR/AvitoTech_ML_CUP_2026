"""Transfer a source-calibrated chronological sequence residual to two fixed anchor families."""

import argparse
import gc
import json

import numpy as np
from avito_ranker.data.flatten import read_feeds, read_flat
from avito_ranker.metrics import ndcg_per_feed
from avito_ranker.training.finetune import check_folds, user_folds

from ..dec04_signal.fit import center, fit
from .density import HOST
from .train import OUT, temporal_split, write_array


def mean_scale(raw, n):
    a = raw.astype("f8")
    off = np.cumsum(n) - n
    centered = a - np.repeat(np.add.reduceat(a, off) / n, n)
    sd = np.repeat(np.sqrt(np.add.reduceat(centered**2, off) / n).clip(1e-5), n).astype(
        "f4"
    )
    return (centered / sd).astype("f4"), sd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("encoder")
    args = p.parse_args()
    folder = OUT.parent / args.encoder
    val, early_fit, waves = temporal_split()
    n = val["M"].to_numpy()
    off = val["cand_off"].to_numpy()
    y = read_flat("val", "cand_target")
    nt = read_feeds("test")["M"].to_numpy()
    x, xt = [
        center(
            np.column_stack(
                [
                    np.load(folder / f"{s}-{field}.npy", mmap_mode="r")
                    for field in ("sequence", "low")
                ]
            ),
            size,
        )
        for s, size in (("val", n), ("test", nt))
    ]
    clean = OUT.parent.parent / "fdx-20pct"
    historical = HOST / "dec04_ensemble/historical-independent"
    source = np.load(clean / "fdx-val.npy")
    offset, _ = mean_scale(source, n)
    folds = user_folds(val["user_id"].to_numpy(), 5)
    check_folds(val["user_id"].to_numpy(), folds)
    held = waves["early"] | waves["late"]
    variant = {}
    receipt = {
        "offset_for_fit": str(clean / "fdx-val.npy"),
        "offset_source_feeds": 630242,
        "encoder_source": str(folder / "pretrain.json"),
        "feature_columns": 22,
        "calibration": "Only source FDX offsets enter the readout fit. Each anchor chooses residual scale on 2069 forward-predicted early feeds.",
    }
    for mode, splits in [
        ("temporal", [(early_fit, np.flatnonzero(held))]),
        ("oof", folds),
    ]:
        dv = np.zeros(len(y), "f4")
        dt = np.zeros(len(xt), "f4")
        for train, valid in splits:
            mask = np.zeros(len(n), bool)
            mask[train] = True
            w = fit(x, offset, y, n, mask).astype("f4")
            mask[:] = False
            mask[valid] = True
            rows = np.repeat(mask, n)
            dv[rows] = x[rows] @ w
            dt += (xt @ w) / len(splits)
        variant[mode] = dv, dt
    del x, xt
    gc.collect()
    for name in ("previous20", "historical-ensemble"):
        dest = folder / ("joint-" + name)
        dest.mkdir(exist_ok=True)
        temporal, oof, test = (
            [source, source, np.load(clean / "fdx-test.npy")]
            if name == "previous20"
            else [
                np.load(historical / f)
                for f in ("temporal-val.npy", "oof-val.npy", "test.npy")
            ]
        )
        _, sd = mean_scale(temporal, n)
        on = waves["early"]
        rows = np.repeat(on, n)
        m = n[on]
        grid = {}
        for alpha in (0.0, 0.125, 0.25, 0.5, 1.0):
            trial = temporal[rows] + alpha * sd[rows] * variant["temporal"][0][rows]
            grid[alpha] = float(
                ndcg_per_feed(trial, y[rows], np.cumsum(m) - m, m).mean()
            )
        alpha = max(grid, key=grid.get)
        card = {"early_scale": grid, "chosen": alpha}
        _, st = mean_scale(test, nt)
        for mode, base in [("temporal", temporal), ("oof", oof)]:
            dv, dt = variant[mode]
            _, scale = mean_scale(base, n)
            v = (base + alpha * scale * dv).astype("f4")
            t = (test + alpha * st * dt).astype("f4")
            assert np.isfinite(v).all() and np.isfinite(t).all()
            before = ndcg_per_feed(base, y, off, n)
            after = ndcg_per_feed(v, y, off, n)
            panels = (
                waves if mode == "temporal" else {"all": np.ones(len(n), bool), **waves}
            )
            card[mode] = {
                k: {
                    "ndcg": float(after[use].mean()),
                    "delta": float((after[use] - before[use]).mean()),
                }
                for k, use in panels.items()
            }
            write_array(dest / f"{mode}-val.npy", v)
            write_array(dest / f"{mode}-test.npy", t)
        print(name, card, flush=True)
        receipt[name] = card
    (folder / "joint-anchors.json").write_text(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
