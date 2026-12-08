"""Fit candidate-wise history corrections under a full-feed conditional choice loss."""

import json
from pathlib import Path
import sys

import numpy as np
import polars as pl
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.audience_item_response.calibrate import anchor, checked_keys, load, rank
from experiments.target_039.error_led_signal.recurrence import BASE_FEATURES, CHRON_FEATURES, WORK
from experiments.target_039.learner.fit import KEYS

PENALTY = 0.002


def inputs(frame):
    b = {k: frame[k].to_numpy().astype(np.float64) for k in BASE_FEATURES}
    base, starts, sizes = anchor(frame, frame["r02"].to_numpy())
    support = b["old_max"] >= 0.80
    region = b["raw_old_only"].astype(bool)
    depth = (-base / 3).clip(-1, 1)

    def count_feature(x, cap=16):
        return np.log1p(x.clip(0, cap)) / np.log1p(cap)

    common = {
        "supported": support, "old_only": region,
        "old_max": ((b["old_max"] - .8) / .2).clip(0, 1),
        "recent_max": ((b["recent_max"] - .6) / .4).clip(0, 1),
        "n_old_85": count_feature(b["old_n85"]), "n_old_80": count_feature(b["old_n80"]),
        "n_recent_85": count_feature(b["recent_n85"]),
        "fraction_old_available": b["old_valid"] / np.maximum(1., b["history_length"] - 32),
        "old_history_length": count_feature(b["old_valid"], 224),
        "old_only_depth": region * depth, "any_old_match_depth": depth,
        "n_old_85_in_region": count_feature(b["old_n85"]) * region,
    }
    shared = {"anchor": base, **{k: v * support for k, v in common.items()}}
    arms = {"support": shared}
    for name, prefix in (("signal", "true_"), ("control", "control_")):
        c = {k: frame[prefix + k].to_numpy().astype(np.float64) for k in CHRON_FEATURES}
        series = {
            "additional_bouts_85": np.maximum(c["episodes85"] - 1., 0.) / 2,
            "additional_bouts_80": np.maximum(c["episodes80"] - 1., 0.) / 2,
            "span_85": count_feature(c["span85"], 223),
            "recency_85": np.where(c["last85"] > 0, 1. - (c["last85"] - 33.) / 224., 0.),
            "gap_85": count_feature(c["gap85"], 223),
            "last_bout_size": count_feature(c["latest_bout85"]),
        }
        localized = {k + "_old_only": v * region for k, v in series.items()}
        arms[name] = {**shared, **series, **localized}
    return arms, starts, sizes, support, region


def fit_listnet(features, y, starts, sizes):
    x = np.array(list(features.values()), dtype=np.float64, order="C").T
    group = np.repeat(np.arange(len(sizes)), sizes)
    counts = np.add.reduceat(y, starts)
    if (counts < 1).any() or not np.isfinite(x).all():
        raise ValueError("Invalid calibration batch")
    mass = y / counts[group]
    penalty = np.full(x.shape[1], PENALTY)
    penalty[0] = 0.

    def objective(coef):
        logits = x @ coef
        centered = logits - np.maximum.reduceat(logits, starts)[group]
        exps = np.exp(centered)
        z = np.add.reduceat(exps, starts)
        loss = (np.log(z).sum() - np.dot(mass, centered)) / len(sizes)
        grad = (x.T @ (exps / z[group] - mass)) / len(sizes)
        return loss + .5 * (penalty * coef) @ coef, grad + penalty * coef

    start = np.zeros(x.shape[1])
    start[0] = .4
    bounds = [(0.1, 3.)] + [(None, None)] * (len(start) - 1)
    fitted = minimize(objective, start, jac=True, bounds=bounds, method="L-BFGS-B",
                      options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 180})
    if not fitted.success:
        raise RuntimeError(fitted.message)
    return fitted.x, float(fitted.fun)


def main():
    fit, held = load()
    path = WORK / "rows.parquet"
    rows = checked_keys(pl.read_parquet(path))
    if rows.height != 1_389_971:
        raise ValueError("Expected complete randomized feature universe")
    fit, held = (f.join(rows, on=KEYS, how="left", validate="1:1", maintain_order="left") for f in (fit, held))
    for f in (fit, held):
        if f.null_count().to_numpy().any():
            raise ValueError("Missing recurrence feature")
    fit_arms, starts, sizes, _, _ = inputs(fit)
    held_arms, _, _, supported, region = inputs(held)
    y = fit["target"].to_numpy()
    baseline_slope = fit_listnet({"anchor": fit_arms["support"]["anchor"]}, y, starts, sizes)[0].item()
    predictions = {}
    report = {}
    for name, features in fit_arms.items():
        coefs, loss = fit_listnet(features, y, starts, sizes)
        scores = np.zeros(len(held))
        if tuple(features) != tuple(held_arms[name]):
            raise ValueError("Inconsistent input feature order")
        for key, coef in zip(features, coefs, strict=True):
            scores += coef * held_arms[name][key]
        predictions[name] = rank(held, scores)
        report[name] = {"penalized_fit_loss": loss, "coefficients": dict(zip(features, coefs, strict=True))}
    for arm, col in (("dose", "true_episodes85"), ("dose_control", "control_episodes85")):
        additional = np.maximum(held[col].to_numpy().astype(np.float64) - 1, 0)
        predictions[arm] = rank(held, baseline_slope * held_arms["support"]["anchor"] + .15 * region * additional)
    out = held.select(*KEYS, pl.Series("supported", supported), pl.Series("target_region", region),
                      *(pl.Series(k, v).cast(pl.UInt16) for k, v in predictions.items()))
    dest = WORK / "predictions.parquet"
    temp = dest.with_suffix(".partial")
    out.write_parquet(temp, compression="zstd")
    temp.replace(dest)
    report.update({"fit_rows": len(fit), "fit_feeds": len(starts), "fit_positives": int(y.sum()),
                   "base_only_slope": baseline_slope, "ridge": PENALTY, "rows_sha256": digest(path),
                   "predictions_sha256": digest(dest)})
    (HERE / "training.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Wrote complete full-feed predictions", digest(dest), flush=True)


if __name__ == "__main__":
    main()
