"""Test production position interactions with latent candidate feature groups."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy import sparse
from scipy.cluster.vq import kmeans2, vq
from scipy.optimize import minimize
from scipy.special import expit

from experiments.target_039.new_signal.positive_regimes import (
    FIT_END, KEYS, PREPARED, R02, TUNE_END, design, load_frame, ordinal,
    paired_bootstrap, per_feed_ndcg, score_frame,
)
from experiments.target_039.strong_supervision.measure import objective

ROOT = Path(__file__).resolve().parents[3]
SID = ROOT / "solution/sid-next-item-20261118/per_feed.parquet"
FIRST_CUT = 1789344000
SECOND_CUT = 1789603200
SEED = 61019
THREADS = 3
ROUTES = 8
POSITION_BREAKS = (1, 3, 6, 12, 24, 50, 100)
WIDTH_BREAKS = (30, 51, 120)
FEATURES = (
    "category_id", "feed_size", "feed_category_count",
    "embedding_cosine", "embedding_missing", "history_cosine_max", "history_cosine_mean",
    "history_category_id_count", "history_category_id_recency",
    *(f"f{i}" for i in range(1, 6)),
    *(f"f{i}_feed_{suffix}" for i in range(1, 6) for suffix in ("rank", "diff")),
)
CLUSTER_FEATURES = (
    *(f"f{i}" for i in range(1, 6)),
    *(f"f{i}_feed_rank" for i in range(1, 6)),
    "embedding_cosine", "history_cosine_max",
)
COMMON = dict(
    metric="None", num_threads=THREADS, seed=SEED, force_col_wise=True,
    verbosity=-1, deterministic=True, max_bin=63, lambda_l2=5.0,
)


def numeric(frame, columns):
    values = frame.select(columns).to_numpy(order="c").astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite prepared feature")
    return values


def defaults(frame):
    atoms = (("f1", 1 / 56), ("f2", 0), ("f3", 1 / 62), ("f5", 0))
    values = [abs(frame[key].to_numpy() - value) <= 2e-7 for key, value in atoms]
    return np.column_stack(values)


def production(cohort_mode):
    paths = sorted((PREPARED / "train").glob("*.parquet"))[:32]
    if len(paths) != 32:
        raise ValueError("Expected the predetermined 32 prepared production shards")
    source = pl.scan_parquet(paths).select(*KEYS, "timestamp", "user_id", "pos", "target", *FEATURES)
    cohort = pl.col("user_id").cast(pl.UInt32) % 5
    modulus = pl.col("feed_id") % 8
    sample = source.filter(pl.col("user_id") > 0)
    day = pl.col("timestamp")
    masks = (
        (day < FIRST_CUT) & (cohort < 3),
        (day >= FIRST_CUT) & (day < SECOND_CUT) & (cohort == 3),
        (day >= SECOND_CUT) & (cohort == 4),
    )
    frames = []
    for j, mask in enumerate(masks):
        cohort_modulus = modulus == 0 if j == 0 or cohort_mode == "pilot" else modulus != 0
        frame = sample.filter(mask & cohort_modulus).sort(*KEYS, "pos").collect()
        maximum = pl.col("pos").max().over("feed_id")
        terminal = pl.when(maximum < 30).then(maximum - 2).otherwise(maximum)
        frames.append(frame.filter(pl.col("pos") != terminal))
    for fit, held in zip(frames[:-1], frames[1:], strict=True):
        if (fit["timestamp"].max() >= held["timestamp"].min()
                or len(set(fit["user_id"]) & set(held["user_id"]))):
            raise ValueError("Invalid production time or user split")
    return frames, [path.name for path in paths]


def features(frame):
    atoms = defaults(frame)
    x = np.column_stack((numeric(frame, FEATURES), atoms)).astype(np.float32)
    return x, atoms


def groups(frame, rng):
    matrix = numeric(frame, CLUSTER_FEATURES)
    sample = matrix[rng.choice(len(matrix), min(80_000, len(matrix)), replace=False)]
    mean = sample.mean(axis=0)
    std = sample.std(axis=0).clip(min=.03)
    centers, _ = kmeans2(((sample - mean) / std).clip(-5, 5), ROUTES,
                         minit="++", iter=24, missing="raise", seed=SEED)
    return mean, std, centers


def infer_groups(frame, cluster):
    mean, std, centers = cluster
    matrix = ((numeric(frame, CLUSTER_FEATURES) - mean) / std).clip(-5, 5)
    return vq(matrix, centers)[0]


def shuffle_groups(frame, code, atoms, rng):
    # The same feed, category and known atoms keep position distribution and
    # observable composition fixed. Only candidate–route assignment changes.
    flags = atoms @ (1 << np.arange(atoms.shape[1]))
    category = frame["category_id"].to_numpy().astype(np.int64)
    if category.min() < 0 or category.max() >= 64:
        raise ValueError("Category falls outside the stratified permutation range")
    strata = (frame["feed_id"].to_numpy().astype(np.int64) * 64 + category) * 16 + flags
    order = np.lexsort((rng.random(len(code)), strata))
    cuts = np.r_[0, 1 + np.flatnonzero(np.diff(strata[order])), len(code)]
    mapping = order.copy()
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        if b - a > 1:
            mapping[a:b] = np.roll(order[a:b], 1)
    np.testing.assert_array_equal(strata[order], strata[mapping])
    shuffled = code.copy()
    shuffled[order] = code[mapping]
    return shuffled


def one_hot(column, width):
    rows = np.arange(len(column), dtype=np.int32)
    return sparse.csr_matrix(
        (np.ones(len(column)), (rows, column)), shape=(len(column), width)
    )


def exposure_features(position, width, atoms, actual, interaction=None):
    n = len(actual)
    bins = len(POSITION_BREAKS) + 1
    feature_bins = np.digitize(position, POSITION_BREAKS)
    width_bins = np.digitize(width, WIDTH_BREAKS)
    terms = [
        sparse.csr_matrix(np.ones((n, 1))), one_hot(actual, ROUTES),
        sparse.csr_matrix(atoms.astype(np.float64)),
        one_hot(feature_bins, bins), one_hot(width_bins * bins + feature_bins, (len(WIDTH_BREAKS) + 1) * bins),
    ]
    for flag in atoms.T:
        terms.append(one_hot(feature_bins, bins).multiply(flag[:, None]))
    if interaction is not None:
        terms.append(one_hot(interaction * bins + feature_bins, ROUTES * bins))
    return sparse.hstack(terms, format="csr")


def likelihood(logit, target):
    return np.logaddexp(0.0, logit) - target * logit


def calibration(x, offset, target):
    penalty = 0.0001
    transposed = x.T

    def objective_fn(coef):
        score = offset + x @ coef
        fit = likelihood(score, target).mean() + penalty * np.dot(coef, coef) / 2
        grad = (transposed @ (expit(score) - target)) / len(target) + penalty * coef
        return fit, grad

    result = minimize(objective_fn, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                      options={"maxiter": 200, "ftol": 1e-12, "gtol": 1e-7})
    if not result.success or not np.isfinite(result.fun):
        raise ValueError(f"Exposure fit did not converge: {result.message}")
    return result.x, int(result.nit)


def fit_production(cohort_mode):
    (train, middle, held), paths = production(cohort_mode)
    rng = np.random.default_rng(SEED)
    clusters = groups(train, rng)
    prior_input, _ = features(train)
    prior = lgb.train(dict(COMMON, objective="binary", num_leaves=31,
                           min_data_in_leaf=256, learning_rate=.065),
                      lgb.Dataset(prior_input, train["target"].to_numpy(), categorical_feature=[0]),
                      num_boost_round=80)

    def frame_data(frame):
        x, atoms = features(frame)
        routes = infer_groups(frame, clusters)
        placebo = shuffle_groups(frame, routes, atoms, rng)
        position, width, y = (frame[k].to_numpy() for k in ("pos", "feed_size", "target"))
        offset = prior.predict(x, raw_score=True, num_threads=THREADS)
        return position, width, atoms, routes, placebo, y, offset

    pos, width, atoms, route, placebo, y, offset = frame_data(middle)
    hp, hw, ha, hr, hplacebo, hy, hoff = frame_data(held)
    models = {}
    loss = {}
    steps = {}
    choices = {"common": (None, None), "route": (route, hr), "placebo": (placebo, hplacebo)}
    for name, (train_route, held_route) in choices.items():
        train_design = exposure_features(pos, width, atoms, route, train_route)
        coef, steps[name] = calibration(train_design, offset, y)
        models[name] = coef
        held_design = exposure_features(hp, hw, ha, hr, held_route)
        loss[name] = likelihood(hoff + held_design @ coef, hy)
    feed_values, starts, size = np.unique(held["feed_id"].to_numpy(), return_index=True, return_counts=True)
    n_user = held["user_id"].to_numpy()[starts]
    gain = {}
    for name in ("common", "placebo"):
        loss_change = np.add.reduceat(loss[name] - loss["route"], starts) / size
        effect = paired_bootstrap(loss_change, n_user)
        gain[name] = {"loss_reduction": effect["delta_ndcg"], "ci95": effect["ci95"]}
    known_pos = np.digitize(hp, POSITION_BREAKS)
    route_exposure = np.bincount(hr * (len(POSITION_BREAKS) + 1) + known_pos,
                                 minlength=ROUTES * (len(POSITION_BREAKS) + 1)).reshape(ROUTES, -1)
    assert len(feed_values) == len(size)
    return prior, models, clusters, {
        "position_sample": cohort_mode, "shards": paths,
        "fit_position_nobs": len(middle), "hold_position_nobs": len(held),
        "train_nobs": len(train), "fit_position_feeds": middle["feed_id"].n_unique(),
        "held_position_feeds": held["feed_id"].n_unique(), "held_position_users": held["user_id"].n_unique(),
        "fit_positives": int(y.sum()), "held_positives": int(hy.sum()),
        "max_source_timestamp": int(held["timestamp"].max()),
        "position_breaks": list(POSITION_BREAKS), "route_position_counts": route_exposure.tolist(),
        "atom_rate_by_held_route": [ha[hr == i].mean(axis=0).tolist() for i in range(ROUTES)],
        "placebo_changed_route_fit": float((route != placebo).mean()),
        "placebo_changed_route_held": float((hr != hplacebo).mean()),
        "fit_iterations": steps, "held_loss_row_mean": {k: float(v.mean()) for k, v in loss.items()},
        "held_loss_gain_by_feed": gain,
        "fingerprint_fields": list(CLUSTER_FEATURES), "fingerprint_centers": clusters[2].tolist(),
        "production_position_interaction": models["route"][-ROUTES * (len(POSITION_BREAKS) + 1):].reshape(ROUTES, -1).tolist(),
    }


def counterfactual(frame, prior, models, clusters):
    common, atoms = features(frame)
    actual = infer_groups(frame, clusters)
    width = frame["feed_size"].to_numpy()
    baseline = prior.predict(common, raw_score=True, num_threads=THREADS)
    probs = {name: np.zeros(len(width), dtype=np.float64) for name in models}
    edges = (0, *POSITION_BREAKS, int(max(width.max(), POSITION_BREAKS[-1])))
    # Integrate over contiguous positions 0..M-1, a label-free approximation
    # because actual evaluation positions and gaps are withheld.
    for start, stop in zip(edges[:-1], edges[1:], strict=True):
        weight = (np.minimum(stop, width) - start).clip(min=0) / width
        if not weight.any():
            continue
        position = np.full(len(width), start, dtype=np.int32)
        basic = exposure_features(position, width, atoms, actual)
        for name, coef in models.items():
            score = baseline + basic @ coef[:basic.shape[1]]
            if name != "common":
                index = actual * (len(POSITION_BREAKS) + 1) + np.digitize(start, POSITION_BREAKS)
                score += coef[basic.shape[1]:][index]
            probs[name] += expit(score) * weight
    return common, actual, probs


def randomized(prior, models, clusters, latest_p):
    frame, r02 = load_frame()
    data = design(frame, r02)
    inputs = pl.read_parquet(sorted((PREPARED / "val").glob("*.parquet")),
                             columns=[*KEYS, "target", *FEATURES]).sort(KEYS)
    if not inputs.select(*KEYS, "target").equals(frame.select(*KEYS, "target")):
        raise ValueError("Production feature layout and validation keys differ")
    fit_me = (data["times"] <= FIT_END)
    fit_me &= ~np.isin(data["users"], data["users"][~fit_me])
    true_fit_time = data["times"] <= FIT_END
    held = ~true_fit_time
    source = fit_me[data["row_group"]]
    evaluate = held[data["row_group"]]
    if len(set(data["users"][fit_me]) & set(data["users"][held])) or latest_p >= int(data["times"].min()):
        raise ValueError("Randomized domains must be isolated")
    sizes = data["groups"][fit_me]
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    target = data["candidate_labels"]
    target_mass = target[source] / np.repeat(np.add.reduceat(target[source], starts), sizes)
    feed, item = data["keys"]
    ref = score_frame(R02 / "ensemble-validation.parquet", frame.filter(evaluate)).to_numpy()
    np.testing.assert_array_equal(ref, data["exact_r02"][evaluate])
    r_feed, r_item, correct = feed[evaluate], item[evaluate], target[evaluate]
    base = per_feed_ndcg(r_feed, correct, ref)[1]
    gate = (data["groups"][held] >= 51) & (data["groups"][held] <= 119)
    sid = pl.read_parquet(SID).sort("feed_id")
    np.testing.assert_array_equal(sid["feed_id"].to_numpy(), data["feed_ids"][held])
    np.testing.assert_allclose(sid["r02"].to_numpy(), base, atol=1e-12, rtol=0)
    incumbent = np.where(gate, sid["deployment_behavioral"].to_numpy(), base)
    metrics = {"r02": base, "sid": incumbent}

    raw, route, scores = counterfactual(inputs, prior, models, clusters)
    common = np.column_stack((data["matrix"], raw, np.eye(ROUTES)[route])).astype(np.float32)
    width = data["groups"][data["row_group"]]
    anchor = data["anchor"]
    params = dict(COMMON, objective=objective(anchor[source], target_mass, starts, sizes),
                  num_leaves=15, min_data_in_leaf=256, learning_rate=.035, lambda_l2=6)
    for name, score in scores.items():
        percentile = (ordinal(feed, item, score) - .5) / width
        x = np.column_stack((common, score, percentile)).astype(np.float32)
        ds = lgb.Dataset(x[source], label=np.zeros(source.sum(), np.float32))
        model = lgb.train(params, ds, num_boost_round=64)
        order = ordinal(r_feed, r_item, anchor[evaluate] + model.predict(x[evaluate], num_threads=THREADS))
        metrics[name] = per_feed_ndcg(r_feed, correct, order)[1]
        blended = ordinal(r_feed, r_item, 3 * ref + order)
        blend_ndcg = per_feed_ndcg(r_feed, correct, blended)[1]
        metrics[f"blend_{name}"] = np.where(gate, incumbent, blend_ndcg)
        print("Fitted R readout", name, flush=True)

    users = data["users"][held]
    early = data["times"][held] <= TUNE_END
    pairs = (("route", "common"), ("route", "placebo"), ("route", "r02"),
             ("blend_route", "blend_placebo"), ("blend_route", "blend_common"), ("blend_route", "sid"))
    outcome = {"fit_feeds": int(fit_me.sum())}
    for wave, mask in (("early", early), ("late", ~early)):
        outcome[wave] = {
            "feeds": int(mask.sum()),
            "ndcg": {name: float(v[mask].mean()) for name, v in metrics.items()},
            "comparisons": {f"{a}_vs_{b}": paired_bootstrap((metrics[a] - metrics[b])[mask], users[mask])
                            for a, b in pairs},
        }
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--position-sample", choices=("pilot", "replication"), default="pilot")
    args = parser.parse_args()
    prior, models, clusters, witness = fit_production(args.position_sample)
    out = {"production": witness}
    print(json.dumps(witness["held_loss_gain_by_feed"]), flush=True)
    if all(v["ci95"][0] > 0 for v in witness["held_loss_gain_by_feed"].values()):
        out["randomized"] = randomized(prior, models, clusters, witness["max_source_timestamp"])
    else:
        out["randomized"] = {"state": "not_run_production_gate"}
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
