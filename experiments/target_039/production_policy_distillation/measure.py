"""Measure transfer of a historically observed production ordering teacher."""

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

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

KEYS = ("feed_id", "item_id")
SEED = 20261119
THREADS = 4
PRODUCTION_ROUNDS = 96
RANDOMIZED_ROUNDS = 64
FEATURES = (
    "category_id", "feed_size", "feed_category_count",
    "embedding_dot", "embedding_cosine", "embedding_missing",
    "history_item_id_count", "history_item_id_recency",
    "history_category_id_count", "history_category_id_recency",
    "history_cosine_max", "history_cosine_mean",
    *(f"f{i}" for i in range(1, 6)),
    *(f"f{i}_feed_{suffix}" for i in range(1, 6) for suffix in ("rank", "diff")),
    "embedding_dot_feed_rank", "embedding_dot_feed_diff",
    "embedding_cosine_feed_rank", "embedding_cosine_feed_diff",
)
COMMON = dict(
    metric="None", num_threads=THREADS, seed=SEED, force_col_wise=True,
    verbosity=-1, deterministic=True,
)


def shuffled_in_feed(values, boundaries):
    rng = np.random.default_rng(SEED)
    shuffled = values.copy()
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        shuffled[start:end] = rng.permutation(values[start:end])
    return shuffled


def order_recovery(feed, target, scores):
    starts = np.flatnonzero(np.r_[True, np.diff(feed) != 0])
    sizes = np.diff(np.r_[starts, len(feed)])

    group = np.repeat(np.arange(len(sizes)), sizes)
    rows = np.arange(len(feed))
    expected = target - np.add.reduceat(target, starts)[group] / sizes[group]
    original_top = target == np.maximum.reduceat(target, starts)[group]
    output = {}
    for name, score in scores.items():
        centered_score = score - np.add.reduceat(score, starts)[group] / sizes[group]
        pred_order = ordinal(feed, rows, score)
        rank = pred_order - (sizes[group] + 1.0) / 2
        cov = np.add.reduceat(expected * rank, starts)
        scale = np.sqrt(
            np.add.reduceat(expected**2, starts) * np.add.reduceat(rank**2, starts)
        )
        valid = (scale > 0) & (np.add.reduceat(centered_score**2, starts) > 0)
        per_feed_recovered = np.add.reduceat(
            (pred_order == sizes[group]) & original_top, starts
        )
        output[name] = {
            "pearson_rank": float((cov[valid] / scale[valid]).mean()),
            "nonconstant_fraction": float(valid.mean()),
            "first_position_accuracy": float(per_feed_recovered.mean()),
            "rmse_of_percentile": float(np.sqrt(np.mean((target - score) ** 2))),
        }
    return output


def train_teachers():
    paths = sorted((PREPARED / "train").glob("*.parquet"))[:24]
    if len(paths) != 24:
        raise ValueError("Expected 24 prepared source shards for the fixed pilot")
    train = [path for index, path in enumerate(paths) if index % 6 != 5]
    validation = [path for index, path in enumerate(paths) if index % 6 == 5]
    last = pl.scan_parquet(paths).select(pl.col("timestamp").max()).collect().item()
    cutoff = last - 2 * 86400
    columns = [*KEYS, "timestamp", "pos", *FEATURES]
    frames = [
        pl.scan_parquet(files)
        .select(columns)
        .filter(period & ((pl.col("feed_id").cast(pl.Int64) % 4) == 0))
        .sort([*KEYS, "pos"])
        .collect()
        for files, period in (
            (train, pl.col("timestamp") <= cutoff),
            (validation, pl.col("timestamp") > cutoff),
        )
    ]
    fit, held = frames
    if fit["timestamp"].max() >= held["timestamp"].min():
        raise ValueError("Production fitting data must precede held production")
    if fit["feed_id"].unique().is_in(held["feed_id"].unique().implode()).any():
        raise ValueError("Production fitting and held sets must have disjoint feeds")
    if any(
        part.select(pl.struct("feed_id", "pos").n_unique()).item() != len(part)
        for part in frames
    ):
        raise ValueError("Each production position must be unique within its feed")
    label_expr = 1.0 - (pl.col("pos").rank().over("feed_id") - 0.5) / pl.len().over("feed_id")
    truth, check = [z.select(label_expr).to_series().to_numpy() for z in frames]
    feeds = fit["feed_id"].to_numpy()
    boundaries = np.r_[0, np.flatnonzero(np.diff(feeds)) + 1, len(fit)]
    placebo = shuffled_in_feed(truth, boundaries)
    params = dict(
        COMMON, objective="regression", num_leaves=31, min_data_in_leaf=256,
        learning_rate=0.07, lambda_l2=5.0, max_bin=63,
    )
    matrix = fit.select(FEATURES).to_numpy(order="c")
    eval_matrix = held.select(FEATURES).to_numpy(order="c")
    models = {}
    for name, labels in (("policy", truth), ("permuted", placebo)):
        dataset = lgb.Dataset(matrix, label=labels, categorical_feature=[0])
        models[name] = lgb.train(params, dataset, num_boost_round=PRODUCTION_ROUNDS)
        print("Fitted P teacher", name, flush=True)
    report = {
        "fit_feeds": fit["feed_id"].n_unique(),
        "fit_rows": len(fit),
        "held_feeds": held["feed_id"].n_unique(),
        "held_rows": len(held),
        "cutoff": cutoff,
        "latest_production": last,
        "held": order_recovery(
            held["feed_id"].to_numpy(), check,
            {name: model.predict(eval_matrix, num_threads=THREADS) for name, model in models.items()},
        ),
    }
    return models, report


def fit_readout(models, last):
    frame, raw = load_frame()
    if last >= frame["timestamp"].min():
        raise ValueError("Production teacher must precede all randomized slates")
    official = pl.read_parquet(
        sorted((PREPARED / "val").glob("*.parquet")), columns=[*KEYS, *FEATURES]
    ).sort(KEYS)
    if not frame.select(KEYS).equals(official.select(KEYS)):
        raise ValueError("Teacher features and OOF scores must align for every candidate")
    data = design(frame, raw)
    old = data["times"] <= FIT_END
    widths = data["groups"]
    users = data["users"]
    sizes = widths[old]
    source = old[data["row_group"]]
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    labels = data["candidate_labels"]
    target = labels[source] / np.repeat(np.add.reduceat(labels[source], starts), sizes)
    anchor = data["anchor"]
    feed, item = data["keys"]
    p_inputs = official.select(FEATURES).to_numpy(order="c")
    x = np.column_stack((data["matrix"], p_inputs)).astype(np.float32)
    width = widths[data["row_group"]]
    params = dict(
        COMMON,
        objective=objective(anchor[source], target, starts, sizes),
        num_leaves=15, min_data_in_leaf=256, learning_rate=0.035,
        lambda_l2=6.0, max_bin=63,
    )
    control_reference = score_frame(
        R02 / "ensemble-validation.parquet", frame.filter(~source)
    ).to_numpy()
    np.testing.assert_array_equal(control_reference, data["exact_r02"][~source])
    p_scores = {
        name: model.predict(p_inputs, num_threads=THREADS) for name, model in models.items()
    }
    f, i, y = feed[~source], item[~source], labels[~source]
    records = {"r02": per_feed_ndcg(f, y, control_reference)[1]}
    for name, prior in p_scores.items():
        ranks = ordinal(feed, item, prior)
        records[f"only_{name}"] = per_feed_ndcg(f, y, ranks[~source])[1]
        p_scores[name] = np.column_stack((prior, (ranks - 0.5) / width))
    for name, extra in (("base", None), *p_scores.items()):
        values = x if extra is None else np.column_stack((x, extra)).astype(np.float32)
        ds = lgb.Dataset(values[source], np.zeros(int(source.sum()), dtype=np.float32))
        m = lgb.train(params, ds, num_boost_round=RANDOMIZED_ROUNDS)
        score = anchor[~source] + m.predict(values[~source], num_threads=THREADS)
        records[name] = per_feed_ndcg(f, y, ordinal(f, i, score))[1]
        print("Fitted R readout", name, flush=True)
    held_times = data["times"][~old]
    waves = (("early", held_times <= TUNE_END), ("late", held_times > TUNE_END))
    out = {}
    for wave, mask in waves:
        out[wave] = {
            "feeds": int(mask.sum()),
            "ndcg": {name: score[mask].mean().item() for name, score in records.items()},
            "delta": {
                f"policy_minus_{name}": paired_bootstrap(
                    (records["policy"] - records[name])[mask], users[~old][mask]
                )
                for name in ("base", "permuted", "r02")
            },
        }
    if [int(old.sum()), out["early"]["feeds"], out["late"]["feeds"]] != [7543, 2069, 4811]:
        raise ValueError("Unexpected randomized split sizes")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination for the results JSON")
    args = parser.parse_args()
    models, production = train_teachers()
    print(production, flush=True)
    randomized = fit_readout(models, production["latest_production"])
    result = {"production": production, "randomized": randomized}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
