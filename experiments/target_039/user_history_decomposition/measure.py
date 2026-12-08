"""Split present user vectors into history-supported and residual directions."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.linalg import solve

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.target_039.new_signal.positive_regimes import (
    FIT_END,
    R02,
    TUNE_END,
    design,
    load_frame,
    ordinal,
    paired_bootstrap,
    per_feed_ndcg,
    score_frame,
)
from experiments.target_039.retrieval.measure import VAL, item_vectors, load_vectors, unit
from experiments.target_039.strong_supervision.measure import objective

KEYS = ("feed_id", "item_id")
HISTORY = ("history__item_id", "history__item_id__embedding_idx", "history__category_id")
LIMIT = 48
MIN_ITEMS = 4
LAMBDA = 0.05
SEED = 20261119


def closest_donor(users, metadata, strata):
    """Choose one feature-only fit donor with matched history support and user cosine."""
    bins = defaultdict(list)
    for i, key in enumerate(strata):
        if key is not None:
            bins[key].append(i)
    result = np.full(len(users), -1, dtype=np.int32)
    for rows in bins.values():
        rows = np.asarray(rows)
        donor = rows[metadata["timestamp"][rows] <= FIT_END]
        if len(donor) == 0:
            continue
        a = users[rows] @ users[donor].T
        same_slate = rows[:, None] == donor[None, :]
        sender, recipient = metadata["user_id"][donor], metadata["user_id"][rows]
        same_person = (recipient[:, None] > 0) & (recipient[:, None] == sender[None, :])
        a[same_slate | same_person] = -np.inf
        j = a.argmax(axis=1)
        available = np.isfinite(a[np.arange(len(rows)), j])
        result[rows[available]] = donor[j[available]]
    return result


def prep_geometry():
    raw = (
        pl.scan_parquet(VAL / "impressions/*.parquet")
        .select(
            "feed_id", "user_id", "timestamp", "user_embedding", "item_id",
            "item_id__embedding_idx",
            *(pl.col(name).list.head(LIMIT) for name in HISTORY),
        )
        .sort("feed_id").collect()
    )
    vectors = load_vectors(VAL)
    users = unit(
        raw["user_embedding"].list.to_array(vectors.shape[1]).to_numpy().astype(np.float32)
    )
    histories = []
    strata = []
    for u, (items, index, category) in zip(users, raw.select(HISTORY).iter_rows()):
        items, index, category = (
            np.asarray(v, dtype=np.int32) for v in (items, index, category)
        )
        have = np.flatnonzero((items > 0) & (index >= 0))
        if len(have):
            _, uniq = np.unique(items[have], return_index=True)
            have = np.sort(have[uniq])
        h = item_vectors(index[have], items[have], vectors)
        keep = np.linalg.norm(h, axis=1) > 0
        h, have = h[keep], have[keep]
        if len(h) < MIN_ITEMS or np.linalg.norm(u) < 0.5:
            histories.append(None)
            strata.append(None)
            continue
        weights = np.exp2(-have / 16.0).astype(np.float32)
        dom = int(np.argmax(np.bincount(category[have], minlength=1)))
        group = int(np.digitize(len(h), [8, 16, 32]))
        histories.append((h, weights / weights.sum()))
        strata.append((dom, group))
    metadata = {k: raw[k].to_numpy() for k in ("timestamp", "user_id")}
    donors = closest_donor(users, metadata, strata)
    available = donors >= 0
    matched = donors[available]
    if (metadata["timestamp"][matched] > FIT_END).any():
        raise ValueError("The donor bank must contain only fit feeds")
    assigned_users = metadata["user_id"][available]
    same = metadata["user_id"][matched] == assigned_users
    if (same & (assigned_users > 0)).any():
        raise ValueError("Donors must differ from the target user whenever known")
    width = raw["item_id"].list.len().to_numpy()
    start = np.r_[0, width.astype(np.int64).cumsum()]
    blocks = np.full((start[-1], 12), np.nan, dtype=np.float32)
    recovery = []
    candidate_lists = raw.select("item_id", "item_id__embedding_idx")
    for i, (ids, index) in enumerate(candidate_lists.iter_rows()):
        other = donors[i]
        if other < 0:
            continue
        h, weights = histories[i]
        center = unit(weights @ h)
        u, v = users[i], users[other]
        actual_axis = np.clip(float(u @ center), -1, 1)
        tangent = unit(v - (v @ center) * center)
        placebo_user = actual_axis * center + np.sqrt(max(0.0, 1 - actual_axis**2)) * tangent
        d = np.sqrt(weights)[:, None] * h
        gram = d @ d.T + LAMBDA * np.eye(len(h), dtype=np.float32)
        coefficients = solve(gram, d @ np.column_stack((u, placebo_user)), assume_a="pos")
        projections = (d.T @ coefficients).T
        real, fake = projections
        true_norm, fake_norm = np.linalg.norm(projections, axis=1)
        recovery.append(
            (i, float(u @ v), float(true_norm), float(fake_norm),
             float(unit(real) @ u), float(unit(fake) @ u))
        )
        fake *= true_norm / max(fake_norm, 1e-8)
        candidate = item_vectors(index, ids, vectors)
        valid = np.linalg.norm(candidate, axis=1) > 0
        compare = candidate[valid]
        cosine = compare @ h.T
        row = start[i] + np.flatnonzero(valid)
        blocks[row, :6] = np.column_stack(
            (
                compare @ u, compare @ center, cosine.max(axis=1), cosine @ weights,
                np.full(len(row), true_norm), np.full(len(row), actual_axis),
            )
        )
        for a, direction in ((6, real), (9, fake)):
            along = unit(direction)
            residue = unit(u - direction)
            independent_history = unit(center - (center @ along) * along)
            blocks[row, a : a + 3] = compare @ np.stack(
                (along, residue, independent_history)
            ).T
    feature_columns = [f"split{i}" for i in range(blocks.shape[1])]
    flattened = raw.select(KEYS).explode("item_id")
    features = flattened.with_columns(
        [pl.Series(name, x) for name, x in zip(feature_columns, blocks.T)]
    ).sort(KEYS)
    return features, feature_columns, np.asarray(recovery), metadata


def readout(extra, columns):
    frame, raw = load_frame()
    if not frame.select(KEYS).equals(extra.select(KEYS)):
        raise ValueError("Released old and decomposed candidate keys differ")
    raw_features = extra.select(columns).to_numpy(order="c")
    present = np.isfinite(raw_features[:, 0])
    data = design(frame, raw)
    old = data["times"] <= FIT_END
    fit = old[data["row_group"]]
    sizes = data["groups"][old]
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    y = data["candidate_labels"]
    target = y[fit] / np.repeat(np.add.reduceat(y[fit], starts), sizes)
    anchor = data["anchor"]
    group_params = dict(
        objective=objective(anchor[fit], target, starts, sizes), num_leaves=15,
        min_data_in_leaf=256, learning_rate=0.035, lambda_l2=6, max_bin=63,
        num_threads=4, deterministic=True, force_col_wise=True, seed=SEED, verbosity=-1,
    )
    reference = score_frame(
        R02 / "ensemble-validation.parquet", frame.filter(~fit)
    ).to_numpy()
    np.testing.assert_array_equal(reference, data["exact_r02"][~fit])
    feeds, ids = (v[~fit] for v in data["keys"])
    score = {"r02": per_feed_ndcg(feeds, y[~fit], reference)[1]}
    x = np.column_stack((data["matrix"], raw_features[:, :6])).astype(np.float32)
    raw_split = raw_features[:, 6:]
    for name, fit_features in (
        ("base", x),
        ("true", np.column_stack((x, raw_split[:, :3]))),
        ("placebo", np.column_stack((x, raw_split[:, 3:]))),
    ):
        train = lgb.Dataset(fit_features[fit], label=np.zeros(int(fit.sum()), dtype=np.float32))
        model = lgb.train(group_params, train, num_boost_round=64)
        live = anchor[~fit] + model.predict(fit_features[~fit], num_threads=4)
        score[name] = per_feed_ndcg(feeds, y[~fit], ordinal(feeds, ids, live))[1]
        print("Fitted", name, flush=True)
    t, u = data["times"][~old], data["users"][~old]
    result = {}
    for wave, mask in (("early", t <= TUNE_END), ("late", t > TUNE_END)):
        held = np.repeat(mask, data["groups"][~old])
        result[wave] = {
            "feeds": int(mask.sum()),
            "covered_candidates": float(present[~fit][held].mean()),
            "covered_positives": float(present[~fit][held & (y[~fit] == 1)].mean()),
            "ndcg": {name: float(ndcg[mask].mean()) for name, ndcg in score.items()},
            "delta": {
                f"true_minus_{arm}": paired_bootstrap((score["true"] - score[arm])[mask], u[mask])
                for arm in ("r02", "base", "placebo")
            },
        }
    if [int(old.sum()), *(v["feeds"] for v in result.values())] != [7543, 2069, 4811]:
        raise ValueError("Unexpected randomized split sizes")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination for the results JSON")
    args = parser.parse_args()
    features, columns, stats, meta = prep_geometry()
    names = (
        "closest_donor_cosine", "own_projection_norm", "donor_projection_norm",
        "own_projection_to_actual_cosine", "donor_projection_to_actual_cosine",
    )
    timestamp = meta["timestamp"][stats[:, 0].astype(np.int64)]
    result = {}
    for name, mask in (
        ("fit", timestamp <= FIT_END),
        ("early", (timestamp > FIT_END) & (timestamp <= TUNE_END)),
        ("late", timestamp > TUNE_END),
    ):
        result[name] = dict(zip(names, stats[mask, 1:].mean(axis=0).tolist()))
        result[name]["supported_feeds"] = int(mask.sum())
    print(result, flush=True)
    randomized = readout(features, columns)
    report = {"geometry": result, "randomized": randomized}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
