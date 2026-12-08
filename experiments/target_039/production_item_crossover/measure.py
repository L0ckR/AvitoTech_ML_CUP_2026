"""Predict within-item response differences from user state, then transfer to randomized slates."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.target_039.new_signal.positive_regimes import (
    FIT_END, KEYS, R02, TUNE_END, design, load_frame, optimize_rank,
    ordinal, per_feed_ndcg, score_frame, standardize,
)
from experiments.target_039.retrieval.measure import TRAIN, VAL, item_vectors, load_vectors, paired_statistics, unit

INDEX = "item_id__embedding_idx"
DIM = 32
RANK_PENALTY = 0.03
RANK_MULTIPLIER = np.sqrt(128)
CUTOFF = 0.999
SEED = 330226


def projections(matrix):
    value = matrix.astype(np.float64)
    basis = np.linalg.eigh(value.T @ value)[1][:, -DIM:]
    return basis.astype(np.float32)


def matched_shuffle(category, pos, cosine_diff, fit):
    rows = np.flatnonzero(fit)
    mix = (category[rows].astype(np.int32) * 7 + pos[rows]) * 6
    mix += np.digitize(cosine_diff[rows], [-.15, -.045, 0, .045, .15])
    rng = np.random.default_rng(SEED)
    ordered = np.lexsort((rng.random(len(rows)), mix))
    start = np.r_[0, 1 + np.flatnonzero(np.diff(mix[ordered])), len(rows)]
    assigned = np.arange(len(fit), dtype=np.int32)
    for a,b in zip(start[:-1], start[1:], strict=True):
        pair_rows = rows[ordered[a:b]]
        assigned[pair_rows] = np.roll(pair_rows, 1)
    return assigned


def pair_arrays(path):
    frame = pl.read_parquet(path).unique(["item_id","phase"], keep="first", maintain_order=True)
    raw_count = frame.height
    train_vectors = load_vectors(TRAIN)
    item_id = frame["item_id"].to_numpy()
    item_a = item_vectors(frame[INDEX].to_numpy(), item_id, train_vectors)
    item_b = item_vectors(frame[INDEX + "_neg"].to_numpy(), item_id, train_vectors)
    user_a = unit(np.asarray(frame["user_embedding"].to_list(), dtype=np.float32))
    user_b = unit(np.asarray(frame["user_embedding_neg"].to_list(), dtype=np.float32))
    stable = ((item_a * item_b).sum(1) >= CUTOFF) & user_a.any(1) & user_b.any(1)
    frame, item_a, user_a, user_b = (
        frame.filter(pl.Series(stable)), item_a[stable], user_a[stable], user_b[stable]
    )
    fit = ~frame["phase"].to_numpy()
    seen_user = np.unique(np.concatenate([frame[k].to_numpy()[fit] for k in ("user_id", "user_id_neg")]))
    seen_item = np.unique(frame["item_id"].to_numpy()[fit])
    held = (~fit & ~np.isin(frame["item_id"].to_numpy(), seen_item)
            & ~np.isin(frame["user_id"].to_numpy(), seen_user)
            & ~np.isin(frame["user_id_neg"].to_numpy(), seen_user))
    if frame["timestamp"].to_numpy()[fit].max() >= frame["timestamp"].to_numpy()[held].min():
        raise ValueError("Production chronology overlaps")
    if np.any(frame["user_id"].to_numpy() == frame["user_id_neg"].to_numpy()):
        raise ValueError("Matched both choices to the same user")
    user_axes = projections(np.concatenate((user_a[fit], user_b[fit])))
    item_axes = projections(item_a[fit])
    delta = user_a - user_b
    cos = (delta * item_a).sum(1)
    flags = (frame["category_id"].to_numpy().astype(np.int32), frame["position_bin"].to_numpy())
    donor = matched_shuffle(*flags, cos, fit)
    keep = fit & (donor != np.arange(len(frame)))
    swapped = donor[keep]
    assert np.all(frame["item_id"].to_numpy()[swapped] != frame["item_id"].to_numpy()[keep])
    assert np.all(flags[0][keep] == flags[0][swapped]) and np.all(flags[1][keep] == flags[1][swapped])
    raw_columns = [cos]
    for name in ("pos", "length", "f1", "f2", "f3", "timestamp"):
        a = frame[name].to_numpy().astype(np.float64)
        b = frame[name + "_neg"].to_numpy().astype(np.float64)
        if name in ("pos", "length"):
            a, b = np.log1p(a), np.log1p(b)
        raw_columns.append(a - b)
    aux = np.column_stack(raw_columns)
    aux /= np.std(aux[keep], axis=0).clip(.01)
    stats = {
        "pairs_before_stable_vector_check": raw_count,
        "pairs_stable": int(stable.sum()),
        "matched_fit_used": int(keep.sum()),
        "paired_heldout_disjoint_items_and_users": int(held.sum()),
        "held_interval_median_hours": float(np.median(frame["delta_second"].to_numpy()[held])/3600),
        "held_median_l1_f1_f2_f3": float(np.median(frame["field_gap"].to_numpy()[held])),
        "held_earliest": int(frame["timestamp"].to_numpy()[held].min()),
        "held_latest": int(frame["timestamp"].to_numpy()[held].max()),
    }
    return (aux, delta @ user_axes, item_a @ item_axes, keep, held, donor,
            user_axes, item_axes, stats)


def fit_model(base, delta, item=None):
    width = base.shape[1]
    seed = np.zeros(width + (DIM * DIM if item is not None else 0))
    penalty = np.r_[np.full(width, 0.01), np.full(len(seed) - width, RANK_PENALTY)]

    def objective(weights):
        nuisance = weights[:width]
        score = base @ nuisance
        if item is not None:
            W = weights[width:].reshape(DIM, DIM)
            score += RANK_MULTIPLIER * np.einsum("ni,ni->n", delta @ W, item)
        residual = -expit(-score) / len(score)
        derivative = base.T @ residual
        if item is not None:
            dW = RANK_MULTIPLIER * (delta.T @ (residual[:, None] * item))
            derivative = np.r_[derivative, dW.reshape(-1)]
        loss = np.logaddexp(0, -score).mean() + .5 * penalty @ (weights**2)
        return loss, derivative + penalty * weights

    out = minimize(objective, seed, jac=True, method="L-BFGS-B",
                   options={"gtol": 1e-7, "ftol": 1e-10, "maxiter": 110})
    if not out.success:
        raise ValueError(f"Pair classifier did not converge: {out.message}")
    return out.x[:width], (out.x[width:].reshape(DIM, DIM) if item is not None else None)


def production(path):
    aux, delta, item, keep, held, donor, users, vectors, stats = pair_arrays(path)
    controls = {}
    models = {}
    outcome = {}
    for name, assignment in (("cosine_nuisance", None), ("real", np.flatnonzero(keep)), ("placebo", donor[keep])):
        nuisance, W = fit_model(aux[keep], delta[keep], item[assignment] if assignment is not None else None)
        score = aux[held] @ nuisance
        if W is not None:
            score += RANK_MULTIPLIER * np.einsum("ni,ni->n", delta[held] @ W, item[held])
            models[name] = W
        logloss = np.logaddexp(0, -score)
        outcome[name] = logloss
        controls[name] = {"logloss": float(logloss.mean()), "accuracy": float(np.mean(score > 0))}
    for arm in ("cosine_nuisance", "placebo"):
        d = outcome["real"] - outcome[arm]
        controls["real_minus_" + arm] = {
            "delta_logloss": float(d.mean()), "standard_error_iid_items": float(d.std(ddof=1) / np.sqrt(len(d))),
        }
    return users, vectors, models, stats, controls


def r_features(frame, user_axes, item_axes, models):
    raw = (pl.scan_parquet(sorted((VAL / "impressions").glob("*.parquet")))
           .select("feed_id", "user_embedding", "item_id", INDEX, "target").sort("feed_id").collect())
    meta = raw.select("feed_id", "user_embedding")
    user = unit(np.asarray(meta["user_embedding"].to_list(), dtype=np.float32))
    items = raw.drop("user_embedding").explode("item_id", INDEX, "target").sort(KEYS)
    if not items.select(*KEYS, "target").equals(frame.select(*KEYS, "target")):
        raise ValueError("Wrong randomized keys or target")
    if not np.array_equal(np.unique(items["feed_id"].to_numpy()), meta["feed_id"].to_numpy()):
        raise ValueError("Candidate and user order differs")
    _, counts = np.unique(items["feed_id"].to_numpy(), return_counts=True)
    vector = load_vectors(VAL)
    ids = items["item_id"].to_numpy()
    index = items[INDEX].to_numpy()
    out = np.zeros((len(items), 3), np.float32)
    per_row = np.repeat(np.arange(len(counts)), counts)
    users_ = user @ user_axes
    projected = {key: users_ @ weights.astype(np.float32) for key, weights in models.items()}
    for start in range(0, len(out), 8192):
        rows = slice(start, start+8192)
        x = item_vectors(index[rows], ids[rows], vector)
        u = user[per_row[rows]]
        out[rows, 0] = np.einsum("ni,ni->n", u, x)
        coordinates = x @ item_axes
        for col, key in enumerate(("real", "placebo"), 1):
            p = projected[key][per_row[rows]]
            out[rows, col] = RANK_MULTIPLIER * np.einsum("ni,ni->n", p, coordinates)
    return out


def randomized(users, items, models, latest):
    frame, nn = load_frame()
    data = design(frame, nn)
    if latest >= data["times"].min():
        raise ValueError("Production pair estimates must precede randomized data")
    feats = r_features(frame, users, items, models)
    fit_slates = data["times"] <= FIT_END
    row_fit = fit_slates[data["row_group"]]
    count = data["groups"]
    y = data["candidate_labels"]
    ref = score_frame(R02 / "ensemble-validation.parquet", frame.filter(~row_fit)).to_numpy()
    np.testing.assert_array_equal(ref, data["exact_r02"][~row_fit])
    held_key = tuple(k[~row_fit] for k in data["keys"])
    grades = {"r02": per_feed_ndcg(held_key[0], y[~row_fit], ref)[1]}
    basis = np.column_stack((data["matrix"], data["anchor"], feats[:, 0]))
    old = data["anchor"][row_fit]
    held = data["anchor"][~row_fit]
    fit_params = {}
    for name, matrix in (("baseline", basis), ("real", np.column_stack((basis, feats[:, 1]))),
                         ("placebo", np.column_stack((basis, feats[:, 2])))):
        x = standardize(matrix, row_fit)
        fitted, training = optimize_rank(x[row_fit], old, y[row_fit], count[fit_slates],
                                        data["idcg"][fit_slates], data["labels_count"][fit_slates] > 1, False)
        if not training["converged"]:
            raise ValueError(f"Randomized readout did not converge in {name}")
        rank = ordinal(*held_key, held + x[~row_fit] @ fitted)
        grades[name] = per_feed_ndcg(held_key[0], y[~row_fit], rank)[1]
        fit_params[name] = training
    users_group = data["users"][~fit_slates]
    early = data["times"][~fit_slates] <= TUNE_END
    result = {}
    for s, take in (("early", early), ("late", ~early)):
        short = take & (count[~fit_slates] <= 50)
        result[s] = {
            "feeds": int(take.sum()),
            "ndcg": {k: float(a[take].mean()) for k,a in grades.items()},
            "comparisons": {k: {
                "all": paired_statistics((grades["real"] - grades[k])[take], users_group[take]),
                "short_delta": float((grades["real"] - grades[k])[short].mean()),
                "order_oracle": float(np.maximum(grades["real"] - grades[k], 0)[take].mean()),
            } for k in ("baseline", "placebo", "r02")},
        }
    return result, fit_params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    users, items, models, stats, training = production(args.pairs)
    print(json.dumps({"production": stats, "predictive": training}), flush=True)
    result, fits = randomized(users, items, models, stats["held_latest"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = {"pair_inventory": stats, "production_holdout": training, "randomized_fit": fits, "randomized": result}
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
