"""Learn local prior-view filtering geometry from historical slate gaps."""

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.target_039.early_slot_supervision.measure import (
    BASE,
    FEATURES,
    paired_objective,
)
from experiments.target_039.new_signal.positive_regimes import (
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
)
from experiments.target_039.strong_supervision.measure import objective

SEED = 20261119
DAY = 86400
KEYS = ("feed_id", "item_id")
RADIUS = 3
BAND = 12
POS_SIZE = 512
MATCH = ("feed_id", "category_id", "pos_band")


def production():
    paths = sorted((PREPARED / "train").glob("*.parquet"))
    if len(paths) != 64:
        raise ValueError("Expected 64 prepared production parts")
    source = pl.scan_parquet(paths).select(*KEYS, "timestamp", "user_id", "pos", *FEATURES)
    scope = source.filter(pl.col("user_id") > 0)
    last = scope.select(pl.col("timestamp").max()).collect().item()
    held_user = (pl.col("user_id").hash(seed=SEED) % 5) == 0
    train = scope.filter(
        (pl.col("timestamp") <= last - 3 * DAY)
        & (~held_user) & ((pl.col("feed_id") % 4) == 0)
    ).sort("feed_id", "pos").collect()
    held = scope.filter(
        (pl.col("timestamp") > last - 2 * DAY) & held_user
    ).sort("feed_id", "pos").collect()
    if train["timestamp"].max() >= held["timestamp"].min():
        raise ValueError("Production fit must precede held")
    if set(train["user_id"]) & set(held["user_id"]):
        raise ValueError("Production fit and held users must be disjoint")
    return train, held, last


def gap_labels(rows):
    ambiguous = rows.filter(
        pl.struct("feed_id", "pos").is_duplicated()
    )["feed_id"].unique()
    rows = rows.filter(~pl.col("feed_id").is_in(ambiguous.implode()))
    if rows.is_empty():
        raise ValueError("No feeds with unambiguous original positions")
    pos = rows["pos"].to_numpy().astype(np.int64)
    feed = rows["feed_id"].to_numpy().astype(np.int64)
    if pos.min() < 0 or pos.max() >= POS_SIZE - RADIUS:
        raise ValueError("Out-of-range original position")
    key = feed * POS_SIZE + pos
    if (np.diff(key) <= 0).any():
        raise ValueError("Original positions must be unique within feed")
    starts = np.r_[0, np.flatnonzero(np.diff(feed)) + 1, len(rows)]
    sizes = np.diff(starts)
    first = np.repeat(pos[starts[:-1]], sizes)
    last = np.repeat(pos[starts[1:] - 1], sizes)
    inside = (pos >= first + RADIUS) & (pos <= last - RADIUS)
    missing = np.zeros(len(pos), dtype=np.int8)
    for shift in (*range(-RADIUS, 0), *range(1, RADIUS + 1)):
        dest = key + shift
        index = np.searchsorted(key, dest).clip(max=len(key) - 1)
        missing += key[index] != dest
    active = inside & (rows["item_id"].to_numpy() > 0)
    supplied = (
        rows.with_columns(
            pl.Series("gap", missing > 0),
            pl.Series("pos_band", pos // BAND),
        ).filter(pl.Series(active))
        .sort([*MATCH, "pos", "item_id"])
    )
    diagnostics = {
        "rows": len(supplied),
        "gap_rate": float(supplied["gap"].mean()),
        "ambiguous_feeds_excluded": len(ambiguous),
    }
    return supplied, diagnostics


def matched_pairs(frame, rng):
    group = frame.select(MATCH).to_numpy()
    changes = np.flatnonzero(np.any(np.diff(group, axis=0) != 0, axis=1))
    boundaries = np.r_[0, changes + 1, len(frame)]
    gap, pos, item = (frame[column].to_numpy() for column in ("gap", "pos", "item_id"))
    out = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        if end - start < 2:
            continue
        index = np.arange(start, end)
        a = index[gap[index]]
        b = index[~gap[index]]
        if not len(a) or not len(b):
            continue
        distance = np.abs(pos[a, None] - pos[b][None, :]).astype(np.float64)
        same = item[a, None] == item[b][None, :]
        cost = distance + same * 1000.0 + rng.random(distance.shape) * 1e-3
        ii, jj = linear_sum_assignment(cost)
        keep = ~same[ii, jj]
        if keep.any():
            out.extend(zip(a[ii[keep]], b[jj[keep]]))
    if not out:
        raise ValueError("No compatible gapped and intact candidates to pair")
    pairs = np.asarray(out, dtype=np.int64)
    left, right = pairs.T
    if not ((group[left] == group[right]).all() and gap[left].all() and (~gap[right]).all()):
        raise ValueError("Pairs must be matched within feed, category and position band")
    return pairs, {
        "pairs": len(pairs),
        "absolute_gap_median": float(np.median(np.abs(pos[left] - pos[right]))),
        "first_gap_candidate_fraction": float(np.mean(pos[left] < pos[right])),
        "feeds_pairs": frame["feed_id"][left].n_unique(),
    }


def teacher():
    train, validation, last = production()
    train, fit_gaps = gap_labels(train)
    validation, held_gaps = gap_labels(validation)
    rng = np.random.default_rng(SEED)
    fit, fit_pairs = matched_pairs(train, rng)
    held, held_pairs = matched_pairs(validation, rng)
    shuffled = fit.copy()
    flips = rng.random(len(fit)) < .5
    shuffled[flips] = shuffled[flips, ::-1]
    p_matrix = train.select(FEATURES).to_numpy(order="c")
    held_matrix = validation.select(FEATURES).to_numpy(order="c")
    print("Gap cohorts", fit_gaps | fit_pairs, held_gaps | held_pairs, flush=True)
    params = dict(
        BASE, objective=paired_objective, num_leaves=31, min_data_in_leaf=128,
        learning_rate=0.05, lambda_l2=5.0,
    )
    output = {
        "last_production_timestamp": last,
        "fit": fit_gaps | fit_pairs, "held": held_gaps | held_pairs,
        "target_flip_fraction": float(flips.mean()), "pair_metrics": {},
    }
    models = {}
    for name, pairs in (("actual", fit), ("shuffled", shuffled)):
        dataset = lgb.Dataset(
            p_matrix[pairs.ravel()], np.zeros(2 * len(pairs), dtype=np.float32),
            categorical_feature=[0],
        )
        model = lgb.train(params, dataset, num_boost_round=96)
        models[name] = model
        prediction = model.predict(held_matrix, num_threads=4)
        margin = prediction[held[:, 0]] - prediction[held[:, 1]]
        output["pair_metrics"][name] = {
            "accuracy": float(((margin > 0) + 0.5 * (margin == 0)).mean()),
            "logloss": float(np.logaddexp(0.0, -margin).mean()),
        }

    return models, output


def readout(models, last):
    frame, nn = load_frame()
    if frame["timestamp"].min() <= last:
        raise ValueError("Production teacher must precede all R")
    p_features = pl.read_parquet(
        sorted((PREPARED / "val").glob("*.parquet")), columns=[*KEYS, *FEATURES]
    ).sort(KEYS)
    if not frame.select(KEYS).equals(p_features.select(KEYS)):
        raise ValueError("OOF and raw inputs are misaligned")
    p_features = p_features.select(FEATURES).to_numpy(order="c")
    d = design(frame, nn)
    source = d["times"] <= FIT_END
    train_rows = source[d["row_group"]]
    widths = d["groups"][source]
    starts = np.r_[0, widths.cumsum()[:-1]]
    labels = d["candidate_labels"]
    y = labels[train_rows] / np.repeat(np.add.reduceat(labels[train_rows], starts), widths)
    anchor = d["anchor"]
    params = dict(
        BASE, objective=objective(anchor[train_rows], y, starts, widths),
        num_leaves=15, min_data_in_leaf=256, learning_rate=0.035, lambda_l2=6.0,
    )
    f, i = d["keys"]
    val = ~train_rows
    ref = score_frame(R02 / "ensemble-validation.parquet", frame.filter(val)).to_numpy()
    np.testing.assert_array_equal(ref, d["exact_r02"][val])
    common = np.column_stack((d["matrix"], p_features)).astype(np.float32)
    all_sizes = d["groups"][d["row_group"]]
    additions = {"base": None}
    for name, model in models.items():
        score = model.predict(p_features, num_threads=4)
        additions[name] = np.column_stack((score, (ordinal(f, i, score) - .5) / all_sizes))
    ndcg = {"r02": per_feed_ndcg(f[val], labels[val], ref)[1]}
    for name, extra in additions.items():
        feature = common if extra is None else np.column_stack((common, extra)).astype(np.float32)
        dataset = lgb.Dataset(
            feature[train_rows], np.zeros(int(train_rows.sum()), dtype=np.float32)
        )
        model = lgb.train(params, dataset, num_boost_round=64)
        score = anchor[val] + model.predict(feature[val], num_threads=4)
        ndcg[name] = per_feed_ndcg(f[val], labels[val], ordinal(f[val], i[val], score))[1]
        print("R readout", name, flush=True)
    times, users = d["times"][~source], d["users"][~source]
    waves = (("early", times <= TUNE_END), ("late", times > TUNE_END))
    if [int(source.sum()), *(int(mask.sum()) for _, mask in waves)] != [7543, 2069, 4811]:
        raise ValueError("Unexpected randomized validation split sizes")
    return {
        name: {
            "feeds": int(mask.sum()),
            "ndcg": {arm: float(v[mask].mean()) for arm, v in ndcg.items()},
            "delta": {
                f"actual_minus_{arm}": paired_bootstrap(
                    (ndcg["actual"] - ndcg[arm])[mask], users[mask]
                )
                for arm in ("base", "shuffled", "r02")
            },
        }
        for name, mask in waves
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination for the results JSON")
    args = parser.parse_args()
    models, production_metrics = teacher()
    print(production_metrics, flush=True)
    randomized = readout(models, production_metrics["last_production_timestamp"])
    result = {"production": production_metrics, "randomized": randomized}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
