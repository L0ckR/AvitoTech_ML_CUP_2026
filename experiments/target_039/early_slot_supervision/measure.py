"""Cross-slate labels at matched exact P positions for transfer to R."""

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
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
THREADS = 4
OUTER = ("category_id", "day", "size_bin", "ending_regime")
FEATURES = (
    "category_id", "feed_size", "feed_category_count", "embedding_dot",
    "embedding_cosine", "embedding_missing", "history_item_id_count",
    "history_item_id_recency", "history_category_id_count", "history_category_id_recency",
    "history_cosine_max", "history_cosine_mean",
    *(f"f{i}" for i in range(1, 6)),
    *(f"f{i}_feed_{feature}" for i in range(1, 6) for feature in ("rank", "diff")),
)
BASE = dict(
    num_threads=THREADS, deterministic=True, force_col_wise=True,
    seed=SEED, verbosity=-1, metric="None", max_bin=63,
)


def production():
    paths = sorted((PREPARED / "train").glob("*.parquet"))
    if len(paths) != 64:
        raise ValueError("Expected 64 prepared production shards")
    known_r = (
        pl.scan_parquet(sorted((PREPARED / "val").glob("*.parquet")))
        .select("user_id").unique().filter(pl.col("user_id") > 0).collect()["user_id"]
    )
    positions = (
        pl.scan_parquet(paths).select("feed_id", "pos")
        .group_by("feed_id").agg(pl.col("pos").max().alias("max_pos"))
    )
    source = (
        pl.scan_parquet(paths)
        .select(*KEYS, "timestamp", "target", "pos", "user_id", *FEATURES)
        .filter(
            pl.col("pos").is_between(0, 29)
            & (pl.col("item_id") > 0)
            & (pl.col("user_id") > 0)
            & (~pl.col("user_id").is_in(known_r.implode()))
        )
        .join(positions, on="feed_id", how="left", validate="m:1")
        .filter(pl.col("max_pos") - pl.col("pos") >= 4)
        .with_columns(
            (pl.col("timestamp") // DAY).alias("day"),
            (pl.col("max_pos") >= 30).alias("ending_regime"),
            pl.sum_horizontal(
                [(pl.col("feed_size") > b).cast(pl.UInt8) for b in (20, 50, 80, 119, 160)]
            ).alias("size_bin"),
            (pl.col("user_id").hash(seed=SEED) % 5 == 0).alias("held_user"),
        )
    )
    last = source.select(pl.col("timestamp").max()).collect().item()
    cuts = (
        (~pl.col("held_user") & (pl.col("timestamp") <= last - 3 * DAY)),
        (pl.col("held_user") & (pl.col("timestamp") > last - 2 * DAY)),
    )
    frames = [
        source.filter(cut).sort([*OUTER, "pos", "feed_id", "item_id"]).collect()
        for cut in cuts
    ]
    if frames[0]["timestamp"].max() >= frames[1]["timestamp"].min():
        raise ValueError("Production fit must precede held")
    if set(frames[0]["user_id"]) & set(frames[1]["user_id"]):
        raise ValueError("Production fit and held users must be disjoint")
    return frames, last


def matched_pairs(frame, rng):
    """Match at exact position, then equalize sample size by the common strata."""
    outer = frame.select(OUTER).to_numpy()
    pos = frame["pos"].to_numpy()
    changes = np.flatnonzero(np.any(np.diff(outer, axis=0) != 0, axis=1))
    boundaries = np.r_[0, changes + 1, len(frame)]
    targets = frame["target"].to_numpy()
    users = frame["user_id"].to_numpy()
    supported = 0
    a, b = [], []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        zones = [[], []]
        inner = np.r_[start, np.flatnonzero(np.diff(pos[start:end]) != 0) + start + 1, end]
        for left, right in zip(inner[:-1], inner[1:]):
            ix = np.arange(left, right)
            if len(ix) < 2:
                continue
            x = rng.permutation(ix[targets[ix] == 1])
            y = rng.permutation(ix[targets[ix] == 0])
            n = min(len(x), len(y))
            if n == 0:
                continue
            x, y = x[:n], y[:n]
            keep = users[x] != users[y]
            zones[int(pos[left] >= 6)].extend(zip(x[keep], y[keep]))
        n = min(map(len, zones))
        if n == 0:
            continue
        supported += 1
        a.append(np.asarray(zones[0], dtype=np.int64)[rng.permutation(len(zones[0]))[:n]])
        b.append(np.asarray(zones[1], dtype=np.int64)[rng.permutation(len(zones[1]))[:n]])
    if supported == 0:
        raise ValueError("No comparable positive/negative pairs across both position zones")
    return np.concatenate(a), np.concatenate(b), supported


def paired_objective(prediction, _):
    margin = prediction[::2] - prediction[1::2]
    probability = expit(-margin)
    grad = np.empty_like(prediction)
    grad[::2], grad[1::2] = -probability, probability
    hess = np.repeat((probability * (1.0 - probability)).clip(min=1e-7), 2)
    return grad, hess


def summarize_pairs(frame, a, b):
    user = frame["user_id"].to_numpy()
    time = frame["timestamp"].to_numpy()
    pos = frame["pos"].to_numpy()
    feed = frame["feed_id"].to_numpy()
    target = frame["target"].to_numpy()
    ending = frame["max_pos"].to_numpy()
    matched = frame.select(OUTER).to_numpy()
    if len(a) != len(b):
        raise ValueError("Early and middle position zones have different pair budgets")
    for pairs in (a, b):
        left, right = pairs.T
        if not (pos[left] == pos[right]).all():
            raise ValueError("Exact positions differ within a supervised pair")
        if (user[left] == user[right]).any() or (feed[left] == feed[right]).any():
            raise ValueError("A supervised pair shares a feed or a user")
        if not (matched[left] == matched[right]).all():
            raise ValueError("A supervised pair crosses matching strata")
        if not ((target[left] == 1) & (target[right] == 0)).all():
            raise ValueError("Each supervised pair must contain one outcome of each class")
        if ((ending - pos)[pairs] < 4).any():
            raise ValueError("A pair contains a terminal production position")
    return {
        "pairs_per_zone": len(a),
        "median_early_position": float(np.median(pos[a[:, 0]])),
        "median_mid_position": float(np.median(pos[b[:, 0]])),
        "median_match_hours_early": float(np.median(np.abs(time[a[:, 0]] - time[a[:, 1]])) / 3600),
        "median_match_hours_mid": float(np.median(np.abs(time[b[:, 0]] - time[b[:, 1]])) / 3600),
        "unique_early_feeds": frame["feed_id"][a.ravel()].n_unique(),
        "unique_mid_feeds": frame["feed_id"][b.ravel()].n_unique(),
    }


def train_teacher():
    (source, held), last = production()
    print("Eligible P rows", len(source), len(held), flush=True)
    rng = np.random.default_rng(SEED)
    a, b, n = matched_pairs(source, rng)
    ae, be, ne = matched_pairs(held, rng)
    shuffled = a.copy()
    flip = rng.random(len(a)) < .5
    shuffled[flip] = shuffled[flip, ::-1]
    x = source.select(FEATURES).to_numpy(order="c")
    held_input = held.select(FEATURES).to_numpy(order="c")
    report = {
        "fit": summarize_pairs(source, a, b),
        "held": summarize_pairs(held, ae, be),
        "fit_outer_strata": n,
        "held_outer_strata": ne,
        "fit_early_shuffle_fraction": float(flip.mean()),
        "last_production_timestamp": last,
        "held_metrics": {},
    }
    params = dict(
        BASE, objective=paired_objective, num_leaves=31, min_data_in_leaf=128,
        learning_rate=0.05, lambda_l2=5.0,
    )
    teachers = {}
    for name, pairs in (("early", a), ("mid", b), ("early_shuffled", shuffled)):
        dataset = lgb.Dataset(
            x[pairs.ravel()], np.zeros(2 * len(pairs), dtype=np.float32),
            categorical_feature=[0],
        )
        model = lgb.train(params, dataset, num_boost_round=96)
        teachers[name] = model
        score = model.predict(held_input, num_threads=THREADS)
        metric = {}
        for zone, paired in (("early", ae), ("mid", be)):
            margin = score[paired[:, 0]] - score[paired[:, 1]]
            metric[zone] = {
                "logloss": float(np.logaddexp(0., -margin).mean()),
                "accuracy": float(((margin > 0) + .5 * (margin == 0)).mean()),
            }
        report["held_metrics"][name] = metric
        print("teacher", name, metric, flush=True)
    return teachers, report


def readout(teachers, last):
    frame, raw = load_frame()
    if last >= frame["timestamp"].min():
        raise ValueError("Teacher fit must precede randomized data")
    official = pl.read_parquet(
        sorted((PREPARED / "val").glob("*.parquet")), columns=[*KEYS, *FEATURES]
    ).sort(KEYS)
    if not frame.select(KEYS).equals(official.select(KEYS)):
        raise ValueError("Raw teacher inputs and OOF keys differ")
    d = design(frame, raw)
    rows_fit = d["times"] <= FIT_END
    fit = rows_fit[d["row_group"]]
    widths = d["groups"][rows_fit]
    starts = np.r_[0, np.cumsum(widths)[:-1]]
    y = d["candidate_labels"]
    target = y[fit] / np.repeat(np.add.reduceat(y[fit], starts), widths)
    anchor = d["anchor"]
    f, i = d["keys"]
    reference = score_frame(
        R02 / "ensemble-validation.parquet", frame.filter(~fit)
    ).to_numpy()
    np.testing.assert_array_equal(reference, d["exact_r02"][~fit])
    p_features = official.select(FEATURES).to_numpy(order="c")
    base = np.column_stack((d["matrix"], p_features)).astype(np.float32)
    params = dict(
        BASE, objective=objective(anchor[fit], target, starts, widths), num_leaves=15,
        min_data_in_leaf=256, learning_rate=0.035, lambda_l2=6.0,
    )
    full_widths = d["groups"][d["row_group"]]
    values = {"base": None}
    for name, model in teachers.items():
        p = model.predict(p_features, num_threads=THREADS)
        values[name] = np.column_stack((p, (ordinal(f, i, p) - .5) / full_widths))
    held_f, held_i, held_y = f[~fit], i[~fit], y[~fit]
    ndcg = {"r02": per_feed_ndcg(held_f, held_y, reference)[1]}
    for name, extra in values.items():
        x = base if extra is None else np.column_stack((base, extra)).astype(np.float32)
        ds = lgb.Dataset(x[fit], np.zeros(int(fit.sum()), dtype=np.float32))
        model = lgb.train(params, ds, num_boost_round=64)
        live = anchor[~fit] + model.predict(x[~fit], num_threads=THREADS)
        ndcg[name] = per_feed_ndcg(held_f, held_y, ordinal(held_f, held_i, live))[1]
        print("readout", name, flush=True)
    times, users = d["times"][~rows_fit], d["users"][~rows_fit]
    waves = (("early", times <= TUNE_END), ("late", times > TUNE_END))
    if [int(rows_fit.sum()), *(int(mask.sum()) for _, mask in waves)] != [7543, 2069, 4811]:
        raise ValueError("Unexpected randomized split sizes")
    return {
        wave: {
            "feeds": int(m.sum()),
            "ndcg": {name: float(x[m].mean()) for name, x in ndcg.items()},
            "delta": {
                f"early_minus_{name}": paired_bootstrap(
                    (ndcg["early"] - ndcg[name])[m], users[m]
                )
                for name in ("early_shuffled", "mid", "base", "r02")
            },
        }
        for wave, m in waves
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination for the results JSON")
    args = parser.parse_args()
    models, p = train_teacher()
    print("Production summary", p, flush=True)
    r = readout(models, p["last_production_timestamp"])
    result = {"production": p, "randomized": r}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
