"""Compare established rankers on the official validation data and write a submission."""

import argparse
import json
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from catboost import CatBoostClassifier, CatBoostRanker, Pool

from evaluate import ranking_metrics, write_submission
from item_priors import HISTORY_FEATURE, PRIOR_FEATURES, add_item_priors, item_priors


KEYS = ["feed_id", "item_id"]
METADATA = {*KEYS, "target", "pos", "timestamp", "user_id"}
BASELINE_FEATURES = ["f1", "f2", "f3", "f4", "f5", "embedding_dot", "embedding_cosine", "embedding_missing", "category_id"]
MODELS = ("baseline", "catboost", "lightgbm", "lightgbm_debiased")
POSITION_UPPER_BOUNDS = (0, 2, 4, 9, 19, 39, 79, 159)


def split_files(data, split):
    files = sorted((data / split).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No prepared Parquet files for {split} in {data}")
    return files


def groups(frame):
    ids = frame["feed_id"].to_numpy()
    if not len(ids):
        raise ValueError("Training and validation each require at least one feed")
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    if len(np.unique(ids[starts])) != len(starts):
        raise ValueError("Each feed must occupy a single contiguous block in the prepared data")
    return np.diff(np.r_[starts, len(ids)])


def validation_split(validation, seed, adapt=False):
    feeds = validation.unique(subset="feed_id")
    if len(feeds) < 2:
        raise ValueError("Validation needs at least two complete feeds")
    tuning_feeds = round(2 * len(feeds) / 3)
    if "timestamp" in feeds and not feeds["timestamp"].null_count():
        times, counts = np.unique(feeds["timestamp"].to_numpy(), return_counts=True)
        first_cut = int(adapt)
        if len(times) >= 2 + first_cut:
            cumulative = counts.cumsum()
            boundary = first_cut + np.argmin(np.abs(cumulative[first_cut:-1] - tuning_feeds))
            timestamps = validation["timestamp"].to_numpy()
            folds = np.where(timestamps <= times[boundary], 1, 2)
            protocol = {
                "strategy": "chronological", "first_timestamp": int(times[0]),
                "last_tuning_timestamp": int(times[boundary]),
                "first_holdout_timestamp": int(times[boundary + 1]), "last_timestamp": int(times[-1]),
            }
            if adapt:
                gaps = np.diff(times[:boundary + 1])
                gap = gaps.argmax()
                wave = gaps[gap] >= 6 * 3600 and min(cumulative[gap], cumulative[boundary] - cumulative[gap]) >= len(feeds) / 10
                cut = gap if wave else np.argmin(np.abs(cumulative[:boundary] - len(feeds) / 3))
                folds[timestamps <= times[cut]] = 0
                protocol.update(
                    adaptation_boundary="timestamp_gap" if wave else "earliest_third",
                    adaptation_feeds=int(cumulative[cut]), adaptation_rows=int(np.count_nonzero(folds == 0)),
                    last_adaptation_timestamp=int(times[cut]), first_tuning_timestamp=int(times[cut + 1]),
                )
            return folds, protocol
    if adapt:
        raise ValueError("Adaptation requires complete timestamps and three distinct validation time buckets")
    feed_ids = feeds["feed_id"].sort()
    order = feed_ids.hash(seed=seed).arg_sort().to_numpy()
    tuning = np.isin(validation["feed_id"].to_numpy(), feed_ids.to_numpy()[order[:tuning_feeds]])
    return np.where(tuning, 1, 2), {"strategy": "feed_hash", "seed": seed}


def catboost_pool(frame, columns, threads, baseline=None):
    return Pool(
        frame.select(columns), label=frame["target"], group_id=frame["feed_id"],
        cat_features=["category_id"], thread_count=threads, baseline=baseline,
    )


def lightgbm_data(frame, columns, position=None, reference=None):
    return lgb.Dataset(
        frame.select(pl.col(columns).cast(pl.Float32)).to_numpy(),
        label=frame["target"].to_numpy(), group=groups(frame), position=position,
        feature_name=columns, categorical_feature=["category_id"], reference=reference,
    )


def fit(name, train, validation, columns, args, init_model=None):
    if name in ("baseline", "catboost", "catboost_val_priors", "catboost_position"):
        position_offset = name == "catboost_position"
        classifier = name in ("catboost_val_priors", "catboost_position")
        params = dict(
            objective="Logloss" if classifier else "YetiRank",
            eval_metric="NDCG:top=30;type=Base" if name == "baseline" else "NDCG:type=Base",
            boosting_type="Plain",
            max_ctr_complexity=1, learning_rate=0.4 if name == "baseline" else 0.12,
            l2_leaf_reg=5, num_trees=args.iterations, random_state=args.seed,
            nan_mode="Min", allow_writing_files=False, thread_count=args.threads, task_type=args.catboost_task,
        )
        if classifier:
            params.update(depth=6, learning_rate=0.08, num_trees=min(args.iterations, 240))
        if args.catboost_task == "GPU":
            params.update(devices=args.devices, gpu_ram_part=0.7 if classifier else 0.8)
        data = train.select("feed_id", "target", *columns, *(["pos"] if position_offset else [])).collect(engine="streaming")
        baseline = None
        if position_offset:
            smoothing = 20
            target = pl.col("target")
            rate = (target.sum().over("pos") + smoothing * target.mean()) / (pl.len().over("pos") + smoothing)
            rates = data.select(rate.clip(1e-6, 1 - 1e-6)).to_series().to_numpy()
            baseline = np.log(rates / (1 - rates)).astype(np.float32)
            params["boost_from_average"] = False
        train_pool = catboost_pool(data, columns, args.threads, baseline=baseline)
        del data
        val_baseline = np.zeros(validation.height, dtype=np.float32) if position_offset else None
        val_pool = catboost_pool(validation, columns, args.threads, baseline=val_baseline)
        model_class = CatBoostClassifier if classifier else CatBoostRanker
        model = model_class(**params).fit(
            train_pool, eval_set=val_pool, verbose=100, use_best_model=True, early_stopping_rounds=50,
        )
        model.save_model(str(args.output / f"{name}.cbm"))
        stats = {"params": model.get_all_params(), "trees": model.tree_count_, "train_rows": train_pool.num_row()}
        if position_offset:
            stats["position_offset_pseudoviews"] = smoothing
        return model, stats

    debiased = name in ("lightgbm_debiased", "lightgbm_binned")
    binned = name == "lightgbm_binned"
    params = dict(
        objective="lambdarank", metric="None", lambdarank_truncation_level=64,
        lambdarank_position_bias_regularization=args.position_reg, learning_rate=0.08, num_leaves=63,
        min_data_in_leaf=100, max_bin=127, force_col_wise=True, seed=args.seed,
        num_threads=args.threads, verbosity=-1, deterministic=True,
    )
    iterations = args.iterations
    if name in ("lightgbm_val", "lightgbm_adapted", "lightgbm_val_priors"):
        params.update(num_leaves=31, learning_rate=0.04)
        iterations = min(iterations, 300)
    train_frame = train.select("feed_id", "target", *columns, *(["pos"] if debiased else [])).collect(engine="streaming")
    train_rows = len(train_frame)
    position = train_frame["pos"].to_numpy() if debiased else None
    if binned:
        position = np.searchsorted(POSITION_UPPER_BOUNDS, position, side="left").astype(np.int32)
    train_set = lightgbm_data(train_frame, columns, position=position)
    del train_frame
    val_set = lightgbm_data(validation, columns, reference=train_set)
    val_ids, val_targets = validation["feed_id"].to_numpy(), validation["target"].to_numpy()

    def ndcg(predictions, _):
        return "ndcg", ranking_metrics(val_ids, val_targets, predictions)["ndcg"], True

    model = lgb.train(
        params, train_set, num_boost_round=iterations, valid_sets=[val_set], init_model=init_model, feval=ndcg,
        callbacks=[lgb.early_stopping(60, first_metric_only=True), lgb.log_evaluation(100)],
    )
    model.save_model(str(args.output / f"{name}.txt"))
    return model, {
        "params": params, "trees": model.current_iteration(), "train_rows": train_rows,
        "iterations_cap": iterations, "checkpoint_metric": "competition_ndcg",
        "position_upper_bounds": POSITION_UPPER_BOUNDS if binned else None,
    }


def predict(model, frame, columns, threads):
    if model is None:
        return frame[columns[0]].to_numpy()
    features = frame.select(columns)
    if isinstance(model, (CatBoostClassifier, CatBoostRanker)):
        features = Pool(features, cat_features=["category_id"], thread_count=threads)
        options = {"prediction_type": "RawFormulaVal"} if isinstance(model, CatBoostClassifier) else {}
        return model.predict(features, thread_count=threads, **options).astype(np.float32)
    matrix = features.select(pl.all().cast(pl.Float32)).to_numpy()
    return model.predict(matrix, num_threads=threads).astype(np.float32)


def percentiles(frame, scores):
    return (
        frame.select("feed_id").with_columns(pl.Series("score", scores))
        .select((pl.col("score").rank(method="average").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32))
        .to_series().to_numpy()
    )


def run(args):
    prior_files = train_files = split_files(args.data, "train")
    if 0 < args.train_shards < len(train_files):
        indices = np.random.default_rng(args.seed).choice(len(train_files), args.train_shards, replace=False)
        train_files = [train_files[index] for index in sorted(indices)]
    train = pl.scan_parquet(train_files)
    features = [column for column in train.collect_schema().names() if column not in METADATA]
    validation = pl.read_parquet(split_files(args.data, "val"))
    priors = None
    prior_features = []
    if args.prior_table:
        columns = pl.read_parquet_schema(args.prior_table)
        prior_features = [*PRIOR_FEATURES, *([HISTORY_FEATURE] if HISTORY_FEATURE in columns else [])]
        priors = pl.read_parquet(args.prior_table, columns=["item_id", *prior_features])
    elif args.item_priors:
        prior_features = list(PRIOR_FEATURES)
        priors = item_priors(pl.scan_parquet(prior_files))
    if priors is not None:
        validation = add_item_priors(validation, priors)
    folds, protocol = validation_split(validation, args.seed, args.adapt)
    adaptation, tuning, holdout = folds == 0, folds == 1, folds == 2
    evaluation = ~adaptation
    tuning_frame = validation.filter(tuning)
    ids, targets = validation["feed_id"].to_numpy(), validation["target"].to_numpy()

    def measure(scores, mask=evaluation):
        return ranking_metrics(ids[mask], targets[mask], scores[mask])

    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "config": {**vars(args), "data": str(args.data), "output": str(args.output)},
        "versions": {package: version(package) for package in ("catboost", "lightgbm", "numpy", "polars")},
        "train_files": [file.name for file in train_files], "validation_split": protocol, "models": {},
    }
    if priors is not None:
        priors.write_parquet(args.output / "item_priors.parquet", compression="zstd")
        report["item_prior_files"] = [args.prior_table] if args.prior_table else [file.name for file in prior_files]
    models, scores, ranks = {}, {}, {}

    def train_candidate(name, data, columns, source, init_from=None):
        print(f"Training {name} on {source}, {len(columns)} features", flush=True)
        init_model = models[init_from][0] if init_from else None
        model, stats = fit(name, data, tuning_frame, columns, args, init_model)
        models[name] = model, columns
        scores[name] = predict(model, validation, columns, args.threads)
        ranks[name] = percentiles(validation, scores[name])
        report["models"][name] = {
            **stats, "features": columns, "init_from": init_from, "tuning": measure(scores[name], tuning),
        }
        (args.output / "run.json").write_text(json.dumps(report, indent=2) + "\n")

    training_models = dict.fromkeys(args.models)
    for name in training_models:
        columns = BASELINE_FEATURES if name == "baseline" else features
        train_candidate(name, train, columns, f"{len(train_files)} shards")
    if args.adapt:
        base = max(
            (name for name in training_models if name.startswith("lightgbm")),
            key=lambda name: report["models"][name]["tuning"]["ndcg"],
            default=None,
        )
        early = validation.filter(adaptation).lazy()
        source = f"{protocol['adaptation_feeds']} early validation feeds"
        train_candidate("lightgbm_val", early, features, source)
        if base is not None:
            train_candidate("lightgbm_adapted", early, features, source, init_from=base)
        if priors is not None:
            train_candidate("lightgbm_val_priors", early, [*features, *prior_features], source)
            train_candidate("catboost_val_priors", early, [*features, *prior_features], source)

    models["embedding_dot"] = None, ["embedding_dot"]
    scores["embedding_dot"] = validation["embedding_dot"].to_numpy()
    ranks["embedding_dot"] = percentiles(validation, scores["embedding_dot"])
    report["models"]["embedding_dot"] = {"tuning": measure(scores["embedding_dot"], tuning)}

    best_name = max(models, key=lambda name: report["models"][name]["tuning"]["ndcg"])
    selected = {best_name: 1.0}
    best_score = report["models"][best_name]["tuning"]["ndcg"]
    for left, right in combinations(models, 2):
        for weight in (0.25, 0.5, 0.75):
            blend = weight * ranks[left] + (1 - weight) * ranks[right]
            score = measure(blend, tuning)["ndcg"]
            if score > best_score:
                best_score = score
                selected = {left: weight, right: 1 - weight}

    blended = len(selected) > 1
    val_scores = sum(weight * ranks[name] for name, weight in selected.items()) if blended else scores[best_name]
    report["selected"] = {
        "weights": selected, "score_type": "within_feed_percentile" if blended else "raw",
        "tuning": measure(val_scores, tuning), "holdout": measure(val_scores, holdout),
        "validation": measure(val_scores),
    }
    for name in models:
        report["models"][name].update(holdout=measure(scores[name], holdout), validation=measure(scores[name]))
    if "baseline" in models:
        report["selected"]["delta_ndcg_vs_baseline"] = {
            part: report["selected"][part]["ndcg"] - report["models"]["baseline"][part]["ndcg"]
            for part in ("tuning", "holdout", "validation")
        }
    validation.select(*KEYS, "target").with_columns(
        pl.Series("tuning", tuning), *(pl.Series(name, prediction) for name, prediction in scores.items()),
    ).filter(evaluation).write_parquet(args.output / "validation_predictions.parquet", compression="zstd")
    (args.output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["selected"], indent=2), flush=True)

    if not args.validation_only:
        test_features = list(dict.fromkeys(column for name in selected for column in models[name][1]))
        test = pl.read_parquet(
            split_files(args.data, "test"), columns=[*KEYS, *(name for name in test_features if name not in prior_features)],
        )
        if any(name in prior_features for name in test_features):
            test = add_item_priors(test, priors)
        test_scores = np.zeros(len(test), dtype=np.float32)
        for name, weight in selected.items():
            model, columns = models[name]
            prediction = predict(model, test, columns, args.threads)
            test_scores += weight * (percentiles(test, prediction) if blended else prediction)
        write_submission(
            test.select(KEYS).with_columns(pl.Series("score", test_scores)),
            args.data / "sample_submission.parquet", args.output / "submission.parquet",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", choices=(*MODELS, "lightgbm_binned", "catboost_position"), nargs="+", default=MODELS)
    parser.add_argument("--train-shards", type=int, default=0, help="Sample this many shards; 0 uses all.")
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--position-reg", type=float, default=0.001)
    parser.add_argument("--catboost-task", choices=("CPU", "GPU"), default="CPU")
    parser.add_argument("--devices", default="0", help="CatBoost GPU device IDs, e.g. 0:1.")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--adapt", action="store_true", help="Train on early validation feeds and fine-tune any production LightGBM.")
    parser.add_argument("--item-priors", action="store_true", help="Also compare historical item priors on the adaptation model.")
    parser.add_argument("--prior-table", help="Read priors generated from older train impressions by item_priors.py.")
    args = parser.parse_args()
    args.adapt |= args.item_priors or args.prior_table is not None
    if args.train_shards < 0 or args.position_reg < 0 or min(args.iterations, args.threads) < 1:
        parser.error("Use nonnegative shard limit and position regularization, positive iterations and threads.")
    run(args)
