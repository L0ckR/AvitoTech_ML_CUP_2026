"""Build keyed candidate-level inputs with OOF training scores and blinded held outcomes."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from experiments.neural_fulltrain_20261117.compare import digest, ordinal
from experiments.target_039.audience_item_response.calibrate import ARCHIVE, checked_keys, load as load_roster
from experiments.target_039.error_led_signal.recurrence import BASE_FEATURES, CHRON_FEATURES, WORK as HISTORY
from experiments.target_039.learner.fit import FIT_END, KEYS, OOF, PREPARED, SCORES, SEEDS, TUNE_END, score_features
from experiments.target_039.new_signal.positive_regimes import CONTEXT
from experiments.target_039.short_real_choice.signal import CACHE, EXPECTED_CACHE
from item_priors import add_item_priors

WORK = Path("/tmp/avito-old-interest-duel")
MODELS = [*SCORES, "production"]
META = [*KEYS, "timestamp", "user_id", "wave", "target", "r02", "rank", "feed_size", "category_id"]
RAW = ["f1", "f2", "f3", "f4", "f5", *[f"f{i}_feed_rank" for i in range(1, 6)],
       "embedding_cosine", "embedding_cosine_feed_rank", "history_category_id_count", "history_category_id_recency",
       "feed_category_count", "item_log_views", "item_engagement", "item_log_history_users"]
DENSE = ["history_32_max", "history_256_max", "same_category_32_max", "same_category_256_max",
         "slate_same_category_max", "slate_same_category_mean", "slate_cos_support_85", "history_vector_count"]
MODEL_FEATURES = [f"{model}_{kind}" for model in MODELS for kind in ("rank", "robust")]
CHRONOLOGY = {arm: [f"{arm}_{k}" for k in CHRON_FEATURES] for arm in ("true", "control")}


def join_exact(left, right):
    if not left.select(KEYS).equals(right.select(KEYS)):
        raise ValueError("Sorted candidate identities or their order differ")
    return left.hstack(right.drop(KEYS))


def score_columns(frame):
    feed, item = (frame[k].to_numpy() for k in KEYS)
    n = frame["feed_size"].to_numpy()
    seed_ranks = []
    ranks = []
    robust = []
    for model in MODELS:
        a = frame[model].to_numpy()
        if not np.isfinite(a).all():
            raise ValueError(f"Missing {model} scores")
        ordered = ordinal(feed, item, a)
        if model.startswith("nn_"):
            seed_ranks.append(ordered)
        ranks.append(pl.Series(f"{model}_rank", (ordered / n).astype(np.float32)))
        raw = pl.col(model)
        scale = raw.quantile(.9).over("feed_id") - raw.quantile(.1).over("feed_id")
        robust.append(((raw - raw.median().over("feed_id")) / scale.clip(lower_bound=1e-6))
                      .clip(-10, 10).cast(pl.Float32).alias(f"{model}_robust"))
    combined = ordinal(feed, item, np.mean(seed_ranks, axis=0, dtype=np.float64))
    return frame.with_columns(*ranks, *robust, pl.Series("rebuilt_r02", combined))


def verify_sources():
    bundle = ROOT / "solution"
    hashes = json.loads((bundle / "report.json").read_text())["sha256"]
    for name in ("catboost.cbm", "lightgbm.txt", "item_priors.parquet"):
        if digest(bundle / name) != hashes[name]:
            raise ValueError(f"Archived source changed: {name}")
    if digest(CACHE) != EXPECTED_CACHE:
        raise ValueError("Unexpected pre-adaptation score cache")
    prior = json.loads((ROOT / "experiments/target_039/error_led_signal/training.json").read_text())
    recurrence = HISTORY / "rows.parquet"
    if digest(recurrence) != prior["rows_sha256"]:
        raise ValueError("History feature checksum changed")
    return {**{name: hashes[name] for name in ("catboost.cbm", "lightgbm.txt", "item_priors.parquet")},
            "production_scores": EXPECTED_CACHE, "recurrence": prior["rows_sha256"],
            "r02_archive": digest(ARCHIVE), "oof_folds": digest(OOF / "folds.parquet"),
            "oof_scores": {name: digest(OOF / f"oof_{name}.parquet") for name in
                           ["catboost", *[f"nn_seed-{s}" for s in SEEDS]]}}


def main(out):
    sources = verify_sources()
    p = pl.read_parquet(sorted((PREPARED / "val").glob("*.parquet"))).sort(KEYS)
    p = add_item_priors(p, pl.read_parquet(ROOT / "solution/item_priors.parquet"))
    p = score_features(p, "val", threads=4)
    prod = pl.read_parquet(CACHE, columns=[*KEYS, "score"]).rename({"score": "production"}).sort(KEYS)
    p = score_columns(join_exact(p, prod)).select(*KEYS, "timestamp", "user_id", "target", "category_id", "feed_size",
                                                "rebuilt_r02", *MODEL_FEATURES, *RAW)
    print("Reconstructed five out-of-sample scores and production-only anchor", flush=True)
    p = join_exact(p, pl.read_parquet(sorted(CONTEXT.glob("*.parquet")), columns=[*KEYS, *DENSE]).sort(KEYS))
    p = join_exact(p, pl.read_parquet(HISTORY / "rows.parquet").sort(KEYS))
    audited = (p["history_32_max"] < .85) & (p["history_256_max"] >= .85)
    if not audited.equals(p["raw_old_only"].cast(pl.Boolean)):
        raise ValueError("Old-only mask does not reproduce the previous error cohort")
    fit, held = load_roster()
    ranks = pl.concat([f.select(*KEYS, "r02") for f in (fit, held)]).sort(KEYS)
    p = p.with_columns(pl.col(KEYS).cast(pl.Int64)).join(ranks, on=KEYS, how="inner", validate="1:1").sort(KEYS)
    if not p.select(KEYS).equals(ranks.select(KEYS)) or not p["rebuilt_r02"].equals(p["r02"]):
        raise ValueError("Candidate universe, or individual r02 ordinals changed")
    p = p.with_columns(
        pl.when(pl.col("timestamp") <= FIT_END).then(0).when(pl.col("timestamp") <= TUNE_END)
        .then(1).otherwise(2).cast(pl.Int8).alias("wave"),
        (pl.col("feed_size") + 1 - pl.col("r02")).cast(pl.UInt16).alias("rank"),
        pl.col("r02").cast(pl.UInt16), pl.col("raw_old_only").cast(pl.Boolean))
    ex = checked_keys(pl.read_parquet(ARCHIVE, columns=[*KEYS, "target"]))
    if not p.filter(pl.col("wave") > 0).select(*KEYS, "target").equals(ex):
        raise ValueError("Validation identities/outcomes do not match exact r02 archive")
    p = p.with_columns(pl.when(pl.col("wave") == 0).then(pl.col("target")).otherwise(-1).cast(pl.Int8).alias("target"))
    num = [*MODEL_FEATURES, *RAW, *DENSE]
    p = p.with_columns(pl.col(num).cast(pl.Float32).fill_nan(-1.).fill_null(-1.)).select(
        *META, *MODEL_FEATURES, *RAW, *DENSE, *BASE_FEATURES, *CHRONOLOGY["true"], *CHRONOLOGY["control"])
    if p.null_count().to_numpy().any() or not p.select(pl.col(num).is_finite().all()).to_numpy().all():
        raise ValueError("Invalid candidate design")
    wave = p.group_by("wave").agg(pl.len().alias("candidates"), pl.col("feed_id").n_unique().alias("feeds"),
                                   pl.col("raw_old_only").sum().alias("old_only")).sort("wave")
    if wave["feeds"].to_list() != [7533, 2069, 4811] or wave["candidates"].to_list() != [726714, 202266, 459944]:
        raise ValueError("Different randomized rosters")
    out.mkdir(parents=True, exist_ok=True)
    partial = out / "candidates.partial"
    dest = out / "candidates.parquet"
    p.write_parquet(partial, compression="zstd")
    partial.replace(dest)
    report = {"sources": sources, "coverage": wave.to_dicts(), "candidates_sha256": digest(dest),
              "candidates_bytes": dest.stat().st_size, "held_target_sentinel": -1,
              "metadata": META, "score_features": MODEL_FEATURES, "observable_features": RAW,
              "context": DENSE, "history_base": BASE_FEATURES, "chronology": CHRONOLOGY,
              "source_design": "Neural and CatBoost fit scores from user-group OOF predictions. Held neural scores from archived per-seed models, CatBoost from the saved classifier. LightGBM from the production-only positional booster. The auxiliary neural score is pre-adaptation for all candidates.",
              "rank_conventions": "rank=1 is best. r02 is integer within-feed ordinal increasing with quality. model_rank is ordinal divided by feed_size; model_robust is median-centered, divided by q90-q10 with floor 1e-6, clipped to [-10,10].",
              "missing_numeric_sentinel": -1.}
    (HERE / "inputs.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"coverage": wave.to_dicts(), "candidates_bytes": dest.stat().st_size, "candidate_sha": report["candidates_sha256"]}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=WORK)
    main(ap.parse_args().output)
