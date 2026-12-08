"""Fit a two-parameter full-list correction on out-of-fold randomized predictions."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from experiments.neural_fulltrain_20261117.compare import digest, ordinal
from experiments.target_039.learner.fit import FIT_END, KEYS, OOF, PREPARED, SEEDS

WORK = Path("/tmp/avito-audience-response-039")
ARCHIVE = ROOT / "solution/history-neural-fulltrain-r02/ensemble-validation.parquet"
PROTOCOL = json.loads((HERE / "protocol.json").read_text())["calibration"]


def checked_keys(frame):
    if frame.select(pl.struct(KEYS).n_unique()).item() != frame.height:
        raise ValueError("Duplicated feed/item key")
    return frame.with_columns(pl.col(KEYS).cast(pl.Int64)).sort(KEYS)


def anchor(frame, ranks):
    _, starts, sizes = np.unique(frame["feed_id"].to_numpy(), return_index=True, return_counts=True)
    n = np.repeat(sizes, sizes)
    if np.any((ranks < 1) | (ranks > n)):
        raise ValueError("Unexpected rank range")
    fraction = (ranks.astype(np.float64) - 0.5) / n
    return np.log(fraction / (1 - fraction)), starts, sizes


def rank(features, score):
    return ordinal(features["feed_id"].to_numpy(), features["item_id"].to_numpy(), score)


def load():
    fields = pl.scan_parquet(sorted((PREPARED / "val").glob("*.parquet")))
    users = fields.select("feed_id", "user_id", "timestamp").unique().collect()
    if users["feed_id"].n_unique() != users.height or users.height != 14_423:
        raise ValueError("Expected one metadata row per randomized feed")
    later = users.filter(pl.col("timestamp") > FIT_END)
    exposed = later.filter(pl.col("user_id") > 0)["user_id"].unique()
    eligible = users.filter(
        (pl.col("timestamp") <= FIT_END) & ~pl.col("user_id").is_in(exposed.implode()).fill_null(False)
    )["feed_id"]
    if eligible.len() != 7_533 or later.height != 6_880:
        raise ValueError("Unexpected calibration/evaluation populations")
    earlier = checked_keys(fields.filter(pl.col("timestamp") <= FIT_END).select(*KEYS, "target").collect())
    oof = []
    for seed in SEEDS:
        pred = checked_keys(pl.read_parquet(OOF / f"oof_nn_seed-{seed}.parquet"))
        if not earlier.equals(pred.select(*KEYS, "target").cast(earlier.schema)):
            raise ValueError(f"OOF key/label mismatch for seed {seed}")
        if not pred["score"].is_finite().all() or pred["score"].null_count():
            raise ValueError(f"Invalid OOF score for seed {seed}")
        oof.append(rank(earlier, pred["score"]))
    earlier = earlier.with_columns(pl.Series("r02", rank(earlier, np.mean(oof, axis=0, dtype=np.float64))))
    earlier = earlier.filter(pl.col("feed_id").is_in(eligible.implode()))
    held = checked_keys(pl.read_parquet(ARCHIVE, columns=[*KEYS, "score"]))
    if set(held["feed_id"].unique()) != set(later["feed_id"]) or held.height != 662_210:
        raise ValueError("Incompatible r02 archive")
    held = held.select(*KEYS, pl.Series("r02", rank(held, held["score"])))
    return earlier, held


def add_signals(frame, rows):
    joined = frame.join(rows, on=KEYS, how="left", validate="1:1", maintain_order="left")
    for name in ("signal", "placebo"):
        if joined[name].null_count() or not joined[name].is_finite().all():
            raise ValueError(f"Missing or non-finite {name}")
    return joined


def scale_on_fit(values, starts, sizes):
    centered = values - np.repeat(np.add.reduceat(values, starts) / sizes, sizes)
    scale = np.sqrt(np.mean(centered**2))
    if not np.isfinite(scale) or scale <= 1e-9:
        raise ValueError("Response table did not vary within earlier randomized feeds")
    return float(scale)


def fit_coefficients(base, signal, target, starts, sizes):
    group = np.repeat(np.arange(len(sizes)), sizes)
    npos = np.add.reduceat(target, starts)
    if npos.min() < 1:
        raise ValueError("Calibration expects randomized feeds with observed positives")
    mass = target / npos[group]

    def optimize(features, bounds):
        def objective(coef):
            scores = features @ coef
            centered = scores - np.maximum.reduceat(scores, starts)[group]
            exp = np.exp(centered)
            z = np.add.reduceat(exp, starts)
            loss = (np.log(z).sum() - np.dot(mass, centered)) / len(starts)
            grad = (features.T @ (exp / z[group] - mass)) / len(starts)
            return loss, grad

        opt = minimize(objective, np.r_[0.6, np.zeros(len(bounds) - 1)], method="L-BFGS-B",
                       bounds=bounds, jac=True, options={"ftol": 1e-13, "gtol": 1e-10})
        if not opt.success:
            raise RuntimeError(opt.message)
        return opt.x, float(opt.fun)

    slope = PROTOCOL["base_slope_bounds"]
    baseline, base_loss = optimize(base[:, None], [slope])
    fitted, loss = optimize(np.column_stack((base, signal)), [slope, PROTOCOL["signal_coefficient_bounds"]])
    return {"anchor_only_slope": float(baseline[0]), "joint_slope": float(fitted[0]),
            "signal_coefficient": float(fitted[1]), "anchor_only_fit_loss": base_loss, "joint_fit_loss": loss}


def main(rows_path, output):
    fit, held = load()
    rows = checked_keys(pl.read_parquet(rows_path, columns=[*KEYS, "signal", "placebo"]))
    if rows.height != 1_389_971:
        raise ValueError("Expected one signal for each official randomized candidate")
    fit, held = (add_signals(frame, rows) for frame in (fit, held))
    fit_base, starts, sizes = anchor(fit, fit["r02"].to_numpy())
    held_base, _, _ = anchor(held, held["r02"].to_numpy())
    scales = {name: scale_on_fit(fit[name].to_numpy().astype(np.float64), starts, sizes)
              for name in ("signal", "placebo")}

    def scaled(frame, name):
        return np.clip(frame[name].to_numpy().astype(np.float64) / scales[name], -4., 4.)

    coefficients = fit_coefficients(fit_base, scaled(fit, "signal"), fit["target"].to_numpy(), starts, sizes)
    predictions = {}
    for name, feature in (("signal", "signal"), ("control", "placebo")):
        x = scaled(held, feature)
        predictions[name] = rank(held, coefficients["joint_slope"] * held_base + coefficients["signal_coefficient"] * x)
        predictions[f"fixed_{name}"] = rank(held, coefficients["anchor_only_slope"] * held_base + 0.15 * x)
    output.parent.mkdir(exist_ok=True, parents=True)
    prediction_frame = held.select(*KEYS, *(pl.Series(name, value).cast(pl.UInt16) for name, value in predictions.items()))
    if max(float(value.max()) for value in predictions.values()) > np.iinfo(np.uint16).max:
        raise ValueError("Ordinal output exceeds UInt16 bounds")
    temp = output.with_suffix(".partial")
    prediction_frame.write_parquet(temp, compression="zstd")
    temp.replace(output)
    report = {
        "r02_archive_sha256": digest(ARCHIVE), "rows_sha256": digest(rows_path),
        "predictions_sha256": digest(output), "calibration_feeds": len(starts),
        "calibration_candidates": len(fit), "calibration_positives": int(fit["target"].sum()),
        "within_feed_rms": scales, **coefficients,
    }
    (HERE / "calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, default=WORK / "rows.parquet")
    parser.add_argument("--output", type=Path, default=WORK / "predictions.parquet")
    args = parser.parse_args()
    main(args.rows, args.output)
