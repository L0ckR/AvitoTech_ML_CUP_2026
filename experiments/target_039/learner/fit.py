"""Train a whole-slate LightGBM stack using strictly OOF base predictions."""

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from catboost import CatBoostClassifier, Pool

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from evaluate import write_submission
from experiments.neural_fulltrain_20261117.compare import (
    ordinal,
    paired_bootstrap,
    per_feed_ndcg,
)
from item_priors import add_item_priors

KEYS = ("feed_id", "item_id")
META = (*KEYS, "target", "timestamp", "user_id")
SEEDS = (666, 42, 2026)
SCORES = [*(f"nn_{s}" for s in SEEDS), "catboost", "lightgbm"]
FIT_END, TUNE_END = 1790110848, 1790233728
PREPARED = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features")
R02 = Path("/tmp/avito-fulltrain/results/train-r02")
OOF = Path("/tmp/avito-fulltrain/hypothesis-results/hypotheses-r02/h1")
TEMPLATE = Path("/tmp/avito-ml-cup-2026/neural-raw/test/sample_submission.parquet")
ITERATIONS = (8, 16, 32, 64, 96, 160, 256)
CONFIGS = {
    "scores_residual": (False, True),
    "context_residual": (True, True),
    "context_direct": (True, False),
}


def load_features(root, split, context):
    paths = sorted((root / split).glob("*.parquet"))
    context_paths = sorted((context / split).glob("*.parquet"))
    if not paths or [p.name for p in paths] != [p.name for p in context_paths]:
        raise ValueError(f"Prepared and contextual shard coverage differs for {split}")
    dense = pl.read_parquet(context_paths)
    data = (
        pl.read_parquet(paths)
        .sort(KEYS)
        .join(dense, on=KEYS, how="left", validate="1:1", maintain_order="left")
    )
    if data["item_norm"].null_count():
        raise ValueError("Context features missing by key")
    priors = pl.read_parquet(ROOT / "solution/item_priors.parquet")
    return add_item_priors(data, priors)


def score_frame(path, features):
    prediction = pl.read_parquet(path).sort(KEYS)
    if not prediction.select(KEYS).equals(features.select(KEYS)):
        raise ValueError(f"Different candidate key coverage in {path}")
    if "target" in prediction and not prediction["target"].equals(features["target"]):
        raise ValueError(f"Different targets in {path}")
    score = prediction["score"]
    if not score.is_finite().fill_null(False).all():
        raise ValueError(f"Invalid scores in {path}")
    return score


def score_features(data, split, threads):
    models = ROOT / "solution"
    tree_cb = CatBoostClassifier().load_model(str(models / "catboost.cbm"))
    tree_lgb = lgb.Booster(model_file=str(models / "lightgbm.txt"))
    score_meta = data.select(*KEYS, "target") if split == "val" else data.select(KEYS)
    fit = (
        data["timestamp"].to_numpy() <= FIT_END
        if split == "val"
        else np.zeros(len(data), dtype=bool)
    )
    held = ~fit
    evaluate = score_meta.filter(held)
    cb = np.asarray(
        tree_cb.predict(
            Pool(
                data.select(tree_cb.feature_names_).filter(held),
                cat_features=["category_id"],
                thread_count=threads,
            ),
            prediction_type="RawFormulaVal",
            thread_count=threads,
        ),
        dtype=np.float32,
    )
    print(json.dumps({"stage": "catboost", "candidates": len(evaluate)}), flush=True)
    paths = {
        seed: R02
        / f"seed-{seed}"
        / ("validation_predictions.parquet" if split == "val" else "submission.parquet")
        for seed in SEEDS
    }
    held_scores = {f"nn_{s}": score_frame(paths[s], evaluate).to_numpy() for s in SEEDS}
    held_scores["catboost"] = cb
    fit_scores = {}
    if split == "val":
        fit_meta = score_meta.filter(fit)
        for seed in SEEDS:
            fit_scores[f"nn_{seed}"] = score_frame(
                OOF / f"oof_nn_seed-{seed}.parquet", fit_meta
            ).to_numpy()
        fit_scores["catboost"] = score_frame(
            OOF / "oof_catboost.parquet", fit_meta
        ).to_numpy()
    score_values = []
    for name, score in held_scores.items():
        aligned = np.empty(len(data), dtype=np.float32)
        aligned[held] = score
        if name in fit_scores:
            aligned[fit] = fit_scores[name]
        score_values.append(pl.Series(name, aligned))
    lgb_cols = tree_lgb.feature_name()
    lgb_score = tree_lgb.predict(
        data.select(pl.col(lgb_cols).cast(pl.Float32)).to_numpy(), num_threads=threads
    )
    print(json.dumps({"stage": "base_scores", "candidates": len(data)}), flush=True)
    return data.with_columns(
        *score_values, pl.Series("lightgbm", lgb_score.astype(np.float32))
    )


def size_groups(frame):
    _, starts = np.unique(frame["feed_id"].to_numpy(), return_index=True)
    starts = np.sort(starts)
    return starts, np.diff(np.r_[starts, len(frame)])


def stack_features(frame):
    feed, item = (frame[k].to_numpy() for k in KEYS)
    _, sizes = size_groups(frame)
    n = np.repeat(sizes, sizes)
    out = {}
    nn_ranks = []
    for name in SCORES:
        score = frame[name].to_numpy()
        ranked = ordinal(feed, item, score)
        if name.startswith("nn_"):
            nn_ranks.append(ranked)
        out[f"{name}_rank"] = ranked / n
    ranked = np.vstack(nn_ranks)
    mean_rank = ranked.mean(axis=0, dtype=np.float64)
    exact_r02 = ordinal(feed, item, mean_rank)
    rank_quantile = (mean_rank - 0.5) / n
    out["nn_mean_rank"] = rank_quantile
    out["nn_rank_spread"] = np.ptp(ranked, axis=0) / n
    out["nn_minus_catboost"] = rank_quantile - out["catboost_rank"]
    out["nn_minus_lightgbm"] = rank_quantile - out["lightgbm_rank"]
    for name in SCORES:
        expr = pl.col(name)
        scale = expr.quantile(0.9).over("feed_id") - expr.quantile(0.1).over("feed_id")
        centered = expr - expr.median().over("feed_id")
        frame = frame.with_columns(
            (centered / scale.clip(lower_bound=1e-6))
            .clip(-10, 10)
            .alias(f"{name}_robust"),
            (expr.max().over("feed_id") - expr).alias(f"{name}_gap"),
        )
    normalized = frame.with_columns(
        pl.Series(k, np.asarray(v, dtype=np.float32)) for k, v in out.items()
    )
    normalized = normalized.with_columns(
        (
            pl.col("nn_mean_rank").max().over("feed_id", "category_id")
            - pl.col("nn_mean_rank")
        ).alias("gap_to_category_best"),
        pl.col("nn_mean_rank")
        .mean()
        .over("feed_id", "category_id")
        .alias("mean_nn_rank_in_category"),
        pl.col("embedding_cosine")
        .rank("average")
        .over("feed_id", "category_id")
        .alias("category_embedding_rank"),
    )
    score_cols = [
        *out,
        *(f"{s}_{stat}" for s in SCORES for stat in ("robust", "gap")),
        "feed_size",
    ]
    full_cols = [
        c
        for c in normalized.columns
        if c not in (*META, *SCORES, "history_item_id_count", "history_item_id_recency")
    ]
    # Order remains identical to r02, even when the constituent rank averages tie.
    q = (exact_r02.astype(np.float64) - 0.5) / n
    return normalized, score_cols, full_cols, 0.6 * np.log(q / (1 - q)), exact_r02


def paired(report, ndcg, base, users):
    report["ndcg"] = float(ndcg.mean())
    report["delta"] = paired_bootstrap(ndcg - base, users)


def metric(frame, score):
    return per_feed_ndcg(
        frame["feed_id"].to_numpy(), frame["target"].to_numpy(), score
    )[1]


def make_ranks(frame, score):
    feed, item = (frame[k].to_numpy() for k in KEYS)
    return ordinal(feed, item, score)


def fit_models(train, score_cols, full_cols, anchor, r02, output, threads):
    time = train["timestamp"].to_numpy()
    fit, tune, late = (
        time <= FIT_END,
        (time > FIT_END) & (time <= TUNE_END),
        time > TUNE_END,
    )
    fit_frame, tune_frame, late_frame = [
        train.filter(mask) for mask in (fit, tune, late)
    ]
    if [
        frame["feed_id"].n_unique() for frame in (fit_frame, tune_frame, late_frame)
    ] != [7543, 2069, 4811]:
        raise ValueError("Wrong fixed split")
    held = train.filter(tune | late)
    baseline = score_frame(R02 / "ensemble-validation.parquet", held).to_numpy()
    np.testing.assert_array_equal(r02[tune | late], baseline)
    base_tune, base_late = metric(tune_frame, r02[tune]), metric(late_frame, r02[late])
    report = {
        "baseline": {"tune": float(base_tune.mean()), "late": float(base_late.mean())},
        "fit_feeds": 7543,
        "tune_feeds": 2069,
        "late_feeds": 4811,
        "experiments": {},
    }
    trials = {}
    for key, (context, residual) in CONFIGS.items():
        print(json.dumps({"stage": "training", "model": key}), flush=True)
        columns = full_cols if context else score_cols
        fit_x = fit_frame.select(pl.col(columns).cast(pl.Float32)).to_numpy(order="c")
        tune_x = tune_frame.select(pl.col(columns).cast(pl.Float32)).to_numpy(order="c")
        _, groups = size_groups(fit_frame)
        data = lgb.Dataset(
            fit_x,
            label=train["target"].to_numpy()[fit],
            group=groups,
            init_score=anchor[fit] if residual else None,
            feature_name=columns,
            categorical_feature=["category_id"] if context else [],
        )
        params = dict(
            objective="lambdarank",
            metric="None",
            lambdarank_truncation_level=64,
            learning_rate=0.035,
            num_leaves=15,
            min_data_in_leaf=350,
            lambda_l2=4,
            max_bin=63,
            force_col_wise=True,
            deterministic=True,
            seed=666,
            num_threads=threads,
            verbosity=-1,
        )
        model = lgb.train(params, data, num_boost_round=max(ITERATIONS))
        scores = []
        for step in ITERATIONS:
            predicted = model.predict(tune_x, num_iteration=step, num_threads=threads)
            if residual:
                predicted += anchor[tune]
            scores.append(
                float(metric(tune_frame, make_ranks(tune_frame, predicted)).mean())
            )
        chosen = int(np.argmax(scores))
        best = ITERATIONS[chosen]
        model.save_model(str(output / f"{key}.txt"), num_iteration=best)
        trials[key] = (columns, residual, model, best)
        report["experiments"][key] = {
            "tuning_curve": dict(zip(ITERATIONS, scores)),
            "features": columns,
            "rounds": best,
            "best_tune": scores[chosen],
        }
        print(
            json.dumps({"model": key, "tune_best": scores[chosen], "rounds": best}),
            flush=True,
        )

    selected = max(trials, key=lambda name: report["experiments"][name]["best_tune"])
    report["selected_by_tune"] = (
        selected
        if report["experiments"][selected]["best_tune"] > base_tune.mean()
        else "r02"
    )
    frame_out = held.select(*KEYS, "target", "timestamp", "user_id").with_columns(
        pl.Series("r02", r02[tune | late])
    )
    for key, (columns, residual, model, best) in trials.items():
        split_reports = {}
        out_scores = np.zeros(len(train), dtype=np.float32)
        for split, mask, subset, base in (
            ("tune", tune, tune_frame, base_tune),
            ("late", late, late_frame, base_late),
        ):
            x = subset.select(pl.col(columns).cast(pl.Float32)).to_numpy(order="c")
            prediction = model.predict(x, num_iteration=best, num_threads=threads)
            if residual:
                prediction += anchor[mask]
            ranks = make_ranks(subset, prediction)
            out_scores[mask] = ranks
            feeds = (
                subset.select("feed_id", "user_id")
                .unique(subset="feed_id")
                .sort("feed_id")
            )
            users = np.where(
                feeds["user_id"].to_numpy() > 0,
                feeds["user_id"].to_numpy(),
                -feeds["feed_id"].to_numpy().astype(np.int64) - 1,
            )
            report_entry = {}
            paired(report_entry, metric(subset, ranks), base, users)
            split_reports[split] = report_entry
        report["experiments"][key].update(split_reports)
        frame_out = frame_out.with_columns(pl.Series(key, out_scores[tune | late]))
    frame_out.write_parquet(output / "validation_scores.parquet", compression="zstd")
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")


def apply_to_test(train, score_cols, full_cols, anchor, r02, output, threads):
    report = json.loads((output / "results.json").read_text())
    best = report["selected_by_tune"]
    if best == "r02":
        raise ValueError("No stack was selected by tuning")
    context, residual = CONFIGS[best]
    columns = full_cols if context else score_cols
    booster = lgb.Booster(model_file=str(output / f"{best}.txt"))
    if columns != booster.feature_name():
        raise ValueError("Test feature order differs from model")
    np.testing.assert_array_equal(
        r02, score_frame(R02 / "submission-ensemble.parquet", train).to_numpy()
    )
    scores = booster.predict(
        train.select(pl.col(columns).cast(pl.Float32)).to_numpy(order="c"),
        num_threads=threads,
    )
    ranks = make_ranks(train, scores + anchor if residual else scores)
    write_submission(
        train.select(*KEYS).with_columns(pl.Series("score", ranks)),
        TEMPLATE,
        output / "submission.parquet",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--split", default="val", choices=("val", "test"))
    args = parser.parse_args()
    frame = load_features(PREPARED, args.split, args.context)
    print(
        json.dumps({"stage": "joined_features", "candidates": len(frame)}), flush=True
    )
    frame = score_features(frame, args.split, args.threads)
    aug, score_cols, full_cols, anchor, rank = stack_features(frame)
    del frame
    args.output.mkdir(parents=True, exist_ok=True)
    if args.split == "val":
        fit_models(aug, score_cols, full_cols, anchor, rank, args.output, args.threads)
    else:
        apply_to_test(
            aug, score_cols, full_cols, anchor, rank, args.output, args.threads
        )
