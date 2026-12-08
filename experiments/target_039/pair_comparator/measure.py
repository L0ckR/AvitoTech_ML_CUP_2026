"""Learn antisymmetric candidate comparisons on chronological OOF slates."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(HERE.parent / "new_signal")]
from category_slots import Slots
from positive_regimes import (
    FIT_END,
    R02,
    TUNE_END,
    design,
    load_frame,
    paired_bootstrap,
    per_feed_ndcg,
    score_frame,
    standardize,
)
from experiments.target_039.learner.context import normalize, retrieve, vectors

RAW = Path("/tmp/avito-model-plan/real_val")
CONTEXT = ("embedding_cosine", "history_cosine_max", "f4_feed_rank", "f5_feed_rank")
COMPONENTS = 8
PENALTY = 0.025
RNG = 666


def image_components(frame, fit_rows):
    impressions = pl.scan_parquet(sorted((RAW / "impressions").glob("*.parquet")))
    keyed = (
        impressions.select("feed_id", "item_id", "item_id__embedding_idx")
        .explode("item_id", "item_id__embedding_idx")
        .sort("feed_id", "item_id")
        .collect()
    )
    if not keyed.select("feed_id", "item_id").equals(
        frame.select("feed_id", "item_id")
    ):
        raise ValueError("Raw vector keys do not match the contextual features")
    pointers = keyed["item_id__embedding_idx"].to_numpy()
    matrix = vectors(RAW)
    distinct = np.unique(pointers[fit_rows & (pointers >= 0)])
    rng = np.random.default_rng(RNG)
    selected = np.sort(rng.choice(distinct, min(len(distinct), 100_000), replace=False))
    unit, length = normalize(matrix[selected].astype(np.float32))
    known = unit[length > 0].astype(np.float64)
    mean = known.mean(axis=0)
    centered = known - mean
    eigen, basis = np.linalg.eigh(centered.T @ centered / len(centered))
    projection = basis[:, -COMPONENTS:].astype(np.float32)
    output = np.empty((len(keyed), COMPONENTS), dtype=np.float32)
    for start in range(0, len(keyed), 65_536):
        span = slice(start, start + 65_536)
        image, norms = retrieve(matrix, pointers[span])
        output[span] = (image - mean.astype(np.float32)) @ projection
        output[span][norms == 0] = np.nan
    standardized = standardize(output, fit_rows).astype(np.float32)
    return standardized, {
        "fit_distinct_images": len(distinct),
        "pca_sample": len(known),
        "explained_variance_share": float(eigen[-COMPONENTS:].sum() / eigen.sum()),
    }


def rms(features):
    scales = np.sqrt(
        np.einsum("ij,ij->j", features, features, dtype=np.float64) / len(features)
    )
    return scales.clip(min=1e-5).astype(np.float32)


def train_pair_model(base, features, weights):
    """Preferences are observed as a positive first item in every fit pair."""
    scales = rms(features)
    matrix = np.ascontiguousarray(features / scales, dtype=np.float64)

    def objective(parameters):
        score = base + matrix @ parameters
        errors = -weights * expit(-score)
        loss = np.dot(weights, np.logaddexp(0.0, -score))
        gradient = matrix.T @ errors
        return loss + 0.5 * PENALTY * np.dot(
            parameters, parameters
        ), gradient + PENALTY * parameters

    result = minimize(
        objective,
        np.zeros(features.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 80, "gtol": 1e-7, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(f"Pair model did not converge: {result.message}")
    return result.x / scales, {
        "fit_objective": float(result.fun),
        "iterations": int(result.nit),
    }


def quadratic(values, i, j):
    return values[:, i] * values[:, j]


def competition_terms(left, right, i, j):
    return left[:, i] * right[:, j] - left[:, j] * right[:, i]


def comparator_matrix(features, weights, i, j):
    antisymmetric = np.zeros((features.shape[1], features.shape[1]), dtype=np.float64)
    antisymmetric[i, j] = weights
    antisymmetric[j, i] = -weights
    return antisymmetric


def expected_wins(slots, additive, h, rival):
    order = slots.anchor_order
    feed, category = slots.feed[order], slots.category[order]
    cuts = np.flatnonzero((feed[:-1] != feed[1:]) | (category[:-1] != category[1:])) + 1
    score = np.empty(len(additive), dtype=np.float64)
    for rows in np.split(order, cuts):
        if len(rows) == 1:
            score[rows] = 0.5
            continue
        a = additive[rows]
        margins = a[:, None] - a[None, :]
        context = h[rows]
        if rival is not None:
            margins += (context @ rival) @ context.T
        score[rows] = (expit(margins).sum(axis=1) - 0.5) / (len(rows) - 1)
    return score


def pair_stats(base, preferred, negative, row_feed, extra):
    score = base[preferred] - base[negative]
    if extra is not None:
        score += extra
    counts = np.bincount(row_feed[preferred], minlength=int(row_feed.max()) + 1)
    weights = 1.0 / counts[row_feed[preferred]]
    weights /= weights.sum()
    return {
        "pairs": len(preferred),
        "feed_balanced_log_loss": float(np.dot(weights, np.logaddexp(0, -score))),
        "feed_balanced_accuracy": float(
            np.dot(weights, (score > 0) + 0.5 * (score == 0))
        ),
    }


def run(output):
    frame, nn = load_frame()
    data = design(frame, nn)
    row_feed, time = data["row_group"], data["times"]
    fit = time <= FIT_END
    early = (time > FIT_END) & (time <= TUNE_END)
    late = time > TUNE_END
    if [int(m.sum()) for m in (fit, early, late)] != [7543, 2069, 4811]:
        raise ValueError("Unexpected split")
    is_fit = fit[row_feed]
    target, base = data["candidate_labels"], data["anchor"]
    feed, item = data["keys"]
    category = frame["category_id"].to_numpy()
    exact = data["exact_r02"]
    np.testing.assert_array_equal(
        exact[~is_fit],
        score_frame(
            R02 / "ensemble-validation.parquet", frame.filter(~is_fit)
        ).to_numpy(),
    )
    raw_context = standardize(data["matrix"], is_fit).astype(np.float32)
    pca, pca_info = image_components(frame, is_fit)
    h = np.column_stack(
        [pca, *(raw_context[:, data["matrix_features"].index(c)] for c in CONTEXT)]
    )
    shared = np.ascontiguousarray(np.column_stack([raw_context, pca]))
    i, j = np.triu_indices(h.shape[1], 1)
    q = quadratic(h, i, j)

    def slots_for(rows):
        return Slots(feed[rows], item[rows], category[rows], exact[rows])

    train_slots = slots_for(is_fit)
    pos, neg, informative = train_slots.comparisons(target[is_fit])
    n_rows = np.flatnonzero(is_fit)
    a, b = n_rows[pos], n_rows[neg]
    counts = np.bincount(row_feed[a], minlength=len(fit))
    weights = 1.0 / counts[row_feed[a]]
    weights /= weights.sum()
    lab_anchor = base[a] - base[b]
    design_diff = shared[a] - shared[b]
    beta = {}
    convergence = {}
    beta["linear"], convergence["linear"] = train_pair_model(
        lab_anchor, design_diff, weights
    )
    beta["quadratic"], convergence["quadratic"] = train_pair_model(
        lab_anchor, np.column_stack([design_diff, q[a] - q[b]]), weights
    )
    beta["rival"], convergence["rival"] = train_pair_model(
        lab_anchor,
        np.column_stack([design_diff, competition_terms(h[a], h[b], i, j)]),
        weights,
    )
    print(
        json.dumps({"stage": "trained", "pairs": len(pos), "convergence": convergence}),
        flush=True,
    )
    width = shared.shape[1]
    rivalry = comparator_matrix(h, beta["rival"][width:], i, j)
    additive = {
        "r02": base,
        "linear": base + shared @ beta["linear"],
        "quadratic": base
        + shared @ beta["quadratic"][:width]
        + q @ beta["quadratic"][width:],
        "rival": base + shared @ beta["rival"][:width],
    }
    report = {
        "fit_pairs": len(pos),
        "fit_informative_categories": informative,
        "pca": pca_info,
        "parameters": {key: len(value) for key, value in beta.items()},
        "convergence": convergence,
        "interaction_context": [f"pc_{n + 1}" for n in range(COMPONENTS)]
        + list(CONTEXT),
        "splits": {},
    }
    for name, selected in (("early", early), ("late", late)):
        rows = selected[row_feed]
        slots = slots_for(rows)
        y = target[rows]
        p, n, _ = slots.comparisons(y)
        rg = np.repeat(np.arange(selected.sum()), data["groups"][selected])
        metrics, diagnostic = {}, {}
        for arm, predicted in additive.items():
            score = predicted[rows]
            relation = rivalry if arm == "rival" else None
            pooled = expected_wins(slots, score, h[rows], relation)
            ranks = slots.assign(pooled)
            slots.verify(ranks)
            if relation is None:
                np.testing.assert_array_equal(ranks, slots.assign(score))
            if arm == "r02":
                np.testing.assert_array_equal(ranks, slots.base)
            _, metrics[arm] = per_feed_ndcg(slots.feed, y, ranks)
            correction = None
            if relation is not None:
                h_hold = h[rows]
                correction = np.einsum("ij,ij->i", h_hold[p] @ relation, h_hold[n])
            diagnostic[arm] = pair_stats(score, p, n, rg, correction)
        by_user = data["users"][selected]
        report["splits"][name] = {
            "ndcg": {arm: float(score.mean()) for arm, score in metrics.items()},
            "pair_diagnostic": diagnostic,
            "comparisons": {
                f"{a}_vs_{b}": paired_bootstrap(metrics[a] - metrics[b], by_user)
                for a, b in (
                    ("rival", "r02"),
                    ("rival", "quadratic"),
                    ("rival", "linear"),
                    ("quadratic", "r02"),
                    ("linear", "r02"),
                )
            },
        }
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    run(parser.parse_args().output)
