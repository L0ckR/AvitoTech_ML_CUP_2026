"""Compare piecewise-linear numeric features against scalar controls on OOF r02."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(HERE.parent / "new_signal")]
from positive_regimes import (
    FIT_END,
    PREPARED,
    R02,
    TUNE_END,
    design,
    load_frame,
    ordinal,
    paired_bootstrap,
    per_feed_ndcg,
    score_frame,
    standardize,
)

FEATURES = [f"f{i}" for i in range(1, 6)]
SLOTS = 128
MIN_CATEGORY_ROWS = 2000
PENALTY = 0.005
SMOOTHNESS = 0.002
KEYS = ("feed_id", "item_id")


def raw_values(context):
    values = (
        pl.scan_parquet(sorted((PREPARED / "val").glob("*.parquet")))
        .select(*KEYS, *FEATURES)
        .sort(KEYS)
        .collect()
    )
    if not values.select(KEYS).equals(context.select(KEYS)):
        raise ValueError("Absolute numeric keys do not match baseline metadata")
    return values.select(FEATURES).to_numpy()


def fit_percentiles(data):
    finite = data[np.isfinite(data)]
    if not len(finite):
        return np.zeros(1), np.full(1, 0.5)
    knots = np.quantile(finite, np.linspace(0.0, 1.0, SLOTS + 1))
    unique, at, counts = np.unique(knots, return_index=True, return_counts=True)
    percentile = (at + (counts - 1) / 2.0) / SLOTS
    return unique, percentile


def quantile_coordinates(values, fit, categories):
    global_pct = np.empty_like(values)
    category_pct = np.empty_like(values)
    unique_knots = {}
    categories_used = {}
    for column, name in enumerate(FEATURES):
        x = values[:, column]
        missing = ~np.isfinite(x)
        overall = fit_percentiles(x[fit])
        global_pct[:, column] = np.interp(x, *overall)
        global_pct[missing, column] = 0.5
        category_pct[:, column] = global_pct[:, column]
        unique_knots[name] = len(overall[0])
        supported = []
        for category in np.unique(categories[fit]):
            rows = categories == category
            donors = rows & fit & ~missing
            if category <= 0 or donors.sum() < MIN_CATEGORY_ROWS:
                continue
            reference = fit_percentiles(x[donors])
            visible = rows & ~missing
            category_pct[visible, column] = np.interp(x[visible], *reference)
            supported.append(int(category))
        categories_used[name] = supported
    return global_pct, category_pct, unique_knots, categories_used


def basis(percentiles):
    """Encode with two neighboring weights that sum to one per feature."""
    n, width = percentiles.shape
    points = np.clip(percentiles, 0.0, 1.0) * SLOTS
    lo = np.minimum(points.astype(np.int32), SLOTS - 1)
    hi_fraction = (points - lo).astype(np.float32)
    lo += (np.arange(width, dtype=np.int32) * (SLOTS + 1))[None]
    indices = np.stack([lo, lo + 1], axis=-1).reshape(-1)
    values = np.stack([1.0 - hi_fraction, hi_fraction], axis=-1).reshape(-1)
    indptr = np.arange(n + 1, dtype=np.int32) * (2 * width)
    block = sparse.csr_matrix((values, indices, indptr), shape=(n, width * (SLOTS + 1)))
    block.eliminate_zeros()
    return block


def smooth(weights):
    differences = np.diff(weights, n=2, axis=1)
    penalty = 0.5 * SMOOTHNESS * np.square(differences).sum()
    gradient = np.zeros_like(weights)
    gradient[:, :-2] += SMOOTHNESS * differences
    gradient[:, 1:-1] -= 2.0 * SMOOTHNESS * differences
    gradient[:, 2:] += SMOOTHNESS * differences
    return penalty, gradient


def fit_model(common, basis_values, anchor, target, groups):
    starts = np.r_[0, np.cumsum(groups)[:-1]]
    group = np.repeat(np.arange(len(groups)), groups)
    k = np.add.reduceat(target, starts)
    if k.min() <= 0:
        raise ValueError("All randomized fit feeds need a positive label")
    labels = target / k[group]
    width = common.shape[1]
    if basis_values:
        lookup = sparse.hstack(
            [basis(values) for values in basis_values], format="csr", dtype=np.float64
        )
        # Scale a whole feature by one fit-only RMS so that weights remain comparable
        # between neighboring knots and a rare knot cannot dominate through rescaling.
        scales = np.sqrt(
            lookup.power(2).sum(axis=0).reshape(-1, SLOTS + 1).sum(axis=1)
            / (len(common) * (SLOTS + 1))
        ).A1
        scales = scales.clip(min=0.02)
        inverse = np.repeat(1 / scales, SLOTS + 1)
        lookup = lookup.multiply(inverse).tocsr()
    else:
        lookup = None
        inverse = np.empty(0)

    def objective(weights):
        raw = anchor + common @ weights[:width]
        if lookup is not None:
            raw += lookup @ weights[width:]
        shift = raw - np.maximum.reduceat(raw, starts)[group]
        e = np.exp(shift)
        z = np.add.reduceat(e, starts)
        loss = (np.log(z).sum() - np.dot(labels, shift)) / len(groups)
        residual = (e / z[group] - labels) / len(groups)
        gradient = common.T @ residual
        if lookup is not None:
            roughness, derivative = smooth(weights[width:].reshape(-1, SLOTS + 1))
            loss += roughness
            gradient = np.r_[gradient, lookup.T @ residual + derivative.reshape(-1)]
        return loss + 0.5 * PENALTY * np.dot(
            weights, weights
        ), gradient + PENALTY * weights

    n_features = width + len(inverse)
    result = minimize(
        objective,
        np.zeros(n_features),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 120, "ftol": 1e-9, "gtol": 1e-7},
    )
    if not np.isfinite(result.fun) or (not result.success and result.status != 1):
        raise RuntimeError(f"Numeric residual failed to converge: {result.message}")
    dense = result.x[:width]
    encoded = (result.x[width:] * inverse).reshape(-1, SLOTS + 1)
    return (
        dense,
        encoded,
        {
            "iterations": int(result.nit),
            "loss": float(result.fun),
            "parameters": n_features,
            "converged": bool(result.success),
        },
    )


def score_model(common, basis_values, base, dense, encoded):
    result = base + common @ dense
    for i, columns in enumerate(basis_values):
        result += basis(columns) @ encoded[
            i * len(FEATURES) : (i + 1) * len(FEATURES)
        ].reshape(-1)
    return result


def run(output):
    frame, nn = load_frame()
    raw = raw_values(frame)
    data = design(frame, nn)
    row_group = data["row_group"]
    time = data["times"]
    fit, early, late = (
        time <= FIT_END,
        (time > FIT_END) & (time <= TUNE_END),
        time > TUNE_END,
    )
    if [int(m.sum()) for m in (fit, early, late)] != [7543, 2069, 4811]:
        raise ValueError("Wrong temporal split")
    fit_rows = fit[row_group]
    expected_r02 = score_frame(
        R02 / "ensemble-validation.parquet", frame.filter(~fit_rows)
    )
    np.testing.assert_array_equal(data["exact_r02"][~fit_rows], expected_r02.to_numpy())
    global_pct, category_pct, knots, valid_categories = quantile_coordinates(
        raw, fit_rows, frame["category_id"].to_numpy()
    )
    core = np.column_stack([data["matrix"], raw, ~np.isfinite(raw)])
    controls = [
        standardize(core, fit_rows),
        standardize(np.column_stack([core, global_pct]), fit_rows),
        standardize(np.column_stack([core, global_pct, category_pct]), fit_rows),
    ]
    del core
    arms = {
        "linear_values": (0, []),
        "global_percentile": (1, []),
        "global_ple": (1, [global_pct]),
        "global_category_percentile": (2, []),
        "global_category_ple": (2, [global_pct, category_pct]),
    }
    feed, item = data["keys"]
    y, anchor = data["candidate_labels"], data["anchor"]
    score = {"r02": data["exact_r02"]}
    fit_info = {}
    for name, (control, coordinates) in arms.items():
        common = controls[control]
        dense, encoded, fit_info[name] = fit_model(
            common[fit_rows],
            [values[fit_rows] for values in coordinates],
            anchor[fit_rows],
            y[fit_rows],
            data["groups"][fit],
        )
        score[name] = ordinal(
            feed, item, score_model(common, coordinates, anchor, dense, encoded)
        )
        print(json.dumps({"arm": name, **fit_info[name]}), flush=True)
    metrics = {}
    for name, values in score.items():
        found, ndcg = per_feed_ndcg(feed, y, values)
        np.testing.assert_array_equal(found, data["feed_ids"])
        metrics[name] = ndcg
    comparisons = [(name, "r02") for name in arms]
    comparisons.extend(
        [
            ("global_percentile", "linear_values"),
            ("global_ple", "global_percentile"),
            ("global_category_ple", "global_category_percentile"),
            ("global_category_ple", "global_ple"),
        ]
    )
    report = {
        "bins_per_feature": SLOTS,
        "fit_candidate_rows": int(fit_rows.sum()),
        "global_unique_knots": knots,
        "category_features_with_local_quantiles": valid_categories,
        "fit_info": fit_info,
        "splits": {},
    }
    for split, selected in (("early", early), ("late", late)):
        report["splits"][split] = {
            "ndcg": {
                name: float(values[selected].mean()) for name, values in metrics.items()
            },
            "comparisons": {
                f"{a}_vs_{b}": paired_bootstrap(
                    metrics[a][selected] - metrics[b][selected], data["users"][selected]
                )
                for a, b in comparisons
            },
        }
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"splits": report["splits"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    run(parser.parse_args().output)
