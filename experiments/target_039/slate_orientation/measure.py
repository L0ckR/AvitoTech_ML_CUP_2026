"""Learn cross-category candidate compatibility from assignment of old slate contents."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.target_039.new_signal.positive_regimes import (
    FIT_END,
    R02,
    TUNE_END,
    ordinal,
    paired_bootstrap,
    per_feed_ndcg,
    score_frame,
)
from experiments.target_039.retrieval.measure import TRAIN, VAL, item_vectors, load_vectors, unit

KEYS = ("feed_id", "item_id")
ITEMS = ("item_id", "item_id__embedding_idx", "category_id")
SEED = 20261119
DAY = 86400
DIM = 32
REG = 0.035


def context(candidate, category):
    """For each category, average normalized centroids of the other categories."""
    usable = np.linalg.norm(candidate, axis=1) > 0
    cat = np.unique(category[usable])
    centers = {
        int(c): unit(candidate[usable & (category == c)].mean(axis=0))
        for c in cat
    }
    directions = {}
    for c in cat:
        just_other = usable & (category != c)
        if just_other.sum() >= 2:
            directions[int(c)] = unit(
                np.mean([value for group, value in centers.items() if group != c], axis=0)
            )
    return directions, usable


def records(src, vectors, rng, held):
    pools = defaultdict(list)
    for feed, when, user, profile, ids, idx, cat in src.iter_rows():
        ids, idx, cat = [np.asarray(v, dtype=np.int32) for v in (ids, idx, cat)]
        candidates = item_vectors(idx, ids, vectors)
        ctx, alive = context(candidates, cat)
        u = unit(np.asarray(profile, dtype=np.float32))
        if not ctx or np.linalg.norm(u) < .5:
            continue
        for c in rng.permutation(list(ctx))[:4]:
            valid = np.flatnonzero(alive & (cat == c))
            if held:
                valid = valid[ids[valid] % 5 == 0]
            else:
                valid = valid[ids[valid] % 5 != 0]
            if len(valid) == 0:
                continue
            i = rng.choice(valid)
            length = int(np.digitize(len(ids), [40, 80, 120, 180]))
            pools[(when // DAY, int(c), length)].append(
                (feed, user, int(ids[i]), candidates[i], ctx[c], u)
            )
    return pools


def sample_pairs(pools):
    differences, meta = [], []
    for rows in pools.values():
        if len(rows) < 2:
            continue
        feed, user, ids = (np.asarray(v) for v in zip(*[row[:3] for row in rows]))
        x, q, u = (np.stack(v) for v in zip(*[row[3:] for row in rows]))
        similarity = x @ x.T
        user_similarity = u @ u.T
        ordinary = x @ q.T
        self_value = ordinary.diagonal()
        margin = self_value[:, None] + self_value[None, :] - ordinary - ordinary.T
        valid = (
            (feed[:, None] != feed[None, :])
            & (user[:, None] != user[None, :])
            & (ids[:, None] != ids[None, :])
            & (similarity >= 0.45)
            & (user_similarity >= 0.35)
            & (np.abs(margin) <= 0.10)
        )
        left, right = np.where(np.triu(valid, 1))
        cost = 1 - similarity[left, right] + 0.5 * (1 - user_similarity[left, right])
        cost += 2 * np.abs(margin[left, right])
        order = np.argsort(cost, kind="stable")
        used = np.zeros(len(rows), dtype=bool)
        for i, j in zip(left[order], right[order]):
            if used[i] or used[j]:
                continue
            used[[i, j]] = True
            differences.append((x[i] - x[j], q[i] - q[j]))
            meta.append((similarity[i, j], user_similarity[i, j], margin[i, j]))
    if not differences:
        raise ValueError("No matched production candidate swaps")
    x, q = map(np.stack, zip(*differences))
    return x, q, np.asarray(meta)


def fit_matrix(x, q, similarity):
    covariance = (x.T @ x + q.T @ q).astype(np.float64) / (2 * len(x))
    eig, direction = np.linalg.eigh(covariance)
    basis = (direction[:, -DIM:] / np.sqrt(eig[-DIM:] + 0.01)).astype(np.float32)
    x0, q0 = x @ basis, q @ basis
    feature = np.einsum("bi,bj->bij", x0, q0).reshape(len(x0), -1).astype(np.float64)
    anchor = 4.0 * similarity
    rng = np.random.default_rng(SEED)
    output = {}
    orientations = (
        ("true", np.ones(len(x))),
        ("shuffled", rng.choice([-1, 1], size=len(x))),
    )
    for name, sign in orientations:
        def loss(w):
            v = anchor + feature @ w
            z = -sign * v
            gradient = (feature.T @ (-sign * expit(z))) / len(x) + REG * w
            return np.logaddexp(0, z).mean() + 0.5 * REG * (w @ w), gradient

        opt = minimize(
            loss, np.zeros(DIM * DIM), jac=True, method="L-BFGS-B",
            options={"maxiter": 48, "ftol": 1e-9},
        )
        if not np.isfinite(opt.fun):
            raise ValueError("Non-finite assignment objective")
        output[name] = opt.x.reshape(DIM, DIM).astype(np.float32)
    return basis, output


def production():
    paths = sorted((TRAIN / "impressions").glob("*.parquet"))
    if len(paths) != 16:
        raise ValueError("Expected 16 raw production shards")
    source = pl.scan_parquet(paths).select(
        "feed_id", "timestamp", "user_id", "user_embedding", *ITEMS,
    ).filter(pl.col("user_id") > 0)
    last = source.select(pl.col("timestamp").max()).collect().item()
    hold_user = (pl.col("user_id").hash(seed=SEED) % 5) == 0
    masks = (
        (~hold_user & (pl.col("timestamp") <= last - 3 * DAY) & (pl.col("feed_id") % 3 == 0)),
        (hold_user & (pl.col("timestamp") > last - 2 * DAY)),
    )
    fit, held = [source.filter(mask).sort("feed_id").collect() for mask in masks]
    if fit["timestamp"].max() >= held["timestamp"].min():
        raise ValueError("Production training must precede the held pairs")
    if set(fit["user_id"]) & set(held["user_id"]):
        raise ValueError("Production time/user split is not disjoint")
    vectors = load_vectors(TRAIN)
    rng = np.random.default_rng(SEED)
    cohorts = [
        records(frame, vectors, rng, is_held)
        for frame, is_held in ((fit, False), (held, True))
    ]
    ids = [set(v[2] for pool in cohort.values() for v in pool) for cohort in cohorts]
    if ids[0] & ids[1]:
        raise ValueError("Production auxiliary item IDs overlap")
    x, q, m = sample_pairs(cohorts[0])
    v, h, n = sample_pairs(cohorts[1])
    basis, models = fit_matrix(x, q, m[:, 2])
    calibrated = minimize_scalar(
        lambda scale: np.logaddexp(0, -scale * m[:, 2]).mean(),
        method="bounded",
        bounds=(0, 256),
    ).x
    score = {"cosine": 4 * n[:, 2], "cosine_calibrated_on_fit": calibrated * n[:, 2]}
    for name, matrix in models.items():
        score[name] = 4 * n[:, 2] + np.sum(((v @ basis) @ matrix) * (h @ basis), axis=1)
    report = {
        "last_production_timestamp": last,
        "fit_candidate_records": sum(map(len, cohorts[0].values())),
        "held_candidate_records": sum(map(len, cohorts[1].values())),
        "fit_pairs": len(x),
        "held_pairs": len(v),
        "fitted_cosine_scale": float(calibrated),
        "held_median_matched_cosines_item_user": np.median(n[:, :2], axis=0).tolist(),
        "pair_metrics": {
            name: {"accuracy": float(np.mean((s > 0) + .5 * (s == 0))),
                   "logloss": float(np.logaddexp(0, -s).mean())}
            for name, s in score.items()
        },
    }
    return basis, models, report


def ranking_in_covered_slots(feeds, items, ref, score, covered):
    positions = np.flatnonzero(covered)
    r02_order = positions[np.lexsort((items[positions], -ref[positions], feeds[positions]))]
    alternative = positions[np.lexsort((items[positions], -score[positions], feeds[positions]))]
    selected = ref.copy()
    selected[alternative] = ref[r02_order]
    return selected


def evaluate(basis, models, last):
    validation = pl.scan_parquet(VAL / "impressions/*.parquet")
    earliest = validation.select(pl.col("timestamp").min()).collect().item()
    if last >= earliest:
        raise ValueError("Production witnesses must precede all randomized feeds")
    raw = (
        validation
        .select("feed_id", "timestamp", "user_id", *ITEMS, "target")
        .filter(pl.col("timestamp") > FIT_END).sort("feed_id").collect()
    )
    vec = load_vectors(VAL)
    n = int(raw["item_id"].list.len().sum())
    covered = np.zeros(n, dtype=bool)
    scores = {name: np.full(n, np.nan, dtype=np.float32) for name in ("cosine", *models)}
    start = 0
    for ids, idx, cat in raw.select(ITEMS).iter_rows():
        ids, idx, cat = [np.asarray(v, dtype=np.int32) for v in (ids, idx, cat)]
        candidate = item_vectors(idx, ids, vec)
        ctx, alive = context(candidate, cat)
        for c, direction in ctx.items():
            group = np.flatnonzero(alive & (cat == c))
            dest = start + group
            covered[dest] = True
            x = candidate[group]
            cos = x @ direction
            scores["cosine"][dest] = 4 * cos
            for name, w in models.items():
                scores[name][dest] = 4 * cos + (x @ basis) @ (w @ (direction @ basis))
        start += len(ids)
    rows = raw.select("feed_id", "item_id", "category_id", "target").explode(
        "item_id", "category_id", "target"
    ).with_columns(
        pl.Series("covered", covered), *[pl.Series(name, s) for name, s in scores.items()]
    ).sort(KEYS)
    ref = score_frame(R02 / "ensemble-validation.parquet", rows).to_numpy()
    f, i, cat, y, included = (
        rows[name].to_numpy() for name in (*KEYS, "category_id", "target", "covered")
    )
    metrics = {"r02": per_feed_ndcg(f, y, ref)[1]}
    for name in scores:
        ranked = ranking_in_covered_slots(f, i, ref, rows[name].to_numpy(), included)
        metrics[f"native_{name}"] = per_feed_ndcg(f, y, ranked)[1]
        blend = ordinal(f, i, 0.75 * ref + 0.25 * ranked)
        metrics[f"blend_{name}"] = per_feed_ndcg(f, y, blend)[1]
    np.testing.assert_array_equal(raw["feed_id"].to_numpy(), np.unique(f))
    timestamps, known = (raw[name].to_numpy() for name in ("timestamp", "user_id"))
    users = np.where(known > 0, known, -raw["feed_id"].to_numpy().astype(np.int64) - 1)
    _, counts = np.unique(f, return_counts=True)
    starts = np.r_[0, counts.cumsum()]
    paired = []
    for j, (begin, end) in enumerate(zip(starts[:-1], starts[1:])):
        local = np.arange(begin, end)
        for a in local[included[local] & (y[local] == 1)]:
            b = local[included[local] & (cat[local] == cat[a]) & (y[local] == 0)]
            if len(b):
                closest = b[np.argmin(np.abs(ref[a] - ref[b]))]
                paired.append((j, a, closest))
    paired = np.asarray(paired, dtype=np.int64)
    waves = (("early", timestamps <= TUNE_END), ("late", timestamps > TUNE_END))
    if [int(wave.sum()) for _, wave in waves] != [2069, 4811]:
        raise ValueError("Unexpected randomized evaluation split sizes")
    pair_scores = {"r02": ref, **{name: rows[name].to_numpy() for name in scores}}
    output = {}
    for name, wave in waves:
        mask = wave[paired[:, 0]]
        if not mask.any():
            raise ValueError("No held randomized pairs share a feed and category")
        a, b = paired[mask, 1:].T
        output[name] = {
            "feeds": int(wave.sum()),
            "covered_candidates": float(included[np.repeat(wave, counts)].mean()),
            "covered_positives": float(included[np.repeat(wave, counts) & (y == 1)].mean()),
            "ndcg": {k: float(v[wave].mean()) for k, v in metrics.items()},
            "delta": {
                f"blend_true_minus_{arm}": paired_bootstrap(
                    (metrics["blend_true"] - metrics[arm])[wave], users[wave]
                ) for arm in ("r02", "blend_cosine", "blend_shuffled")
            },
            "within_category_pair_accuracy": {
                "pairs": int(mask.sum()),
                **{
                    k: float(
                        ((z[a] > z[b]) + .5 * (z[a] == z[b])).mean()
                    ) for k, z in pair_scores.items()
                },
            },
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination for the results JSON")
    args = parser.parse_args()
    basis, model, report = production()
    print("Production", report, flush=True)
    waves = evaluate(basis, model, report["last_production_timestamp"])
    result = {"production": report, "randomized": waves}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
