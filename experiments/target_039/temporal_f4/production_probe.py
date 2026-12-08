"""Compare two production-only corrections for f4 drift in a tree ranker."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.neural_fulltrain_20261117.compare import digest, ordinal, paired_bootstrap, per_feed_ndcg
from experiments.target_039.vector_boost.measure import (
    EXCLUDED, FIT_END, KEYS, ORIGINAL, POSITIONS, SEED, SID, TMP, TUNE_END, read_data,
)

REFERENCE_TIME = int(datetime(2026, 9, 16, tzinfo=timezone.utc).timestamp())
SECONDS_PER_DAY = 86400
ROUNDS = 96


def nonlinear_f4(value, elapsed_days, clock, *, steps=None):
    lo, hi = clock["output_clip"]
    knots, rates = clock["f4_knots"], clock["daily_rate"]
    if steps is None:
        steps = max(1, int(np.ceil(np.abs(elapsed_days).max() * 4)))
    step = elapsed_days / steps
    for _ in range(steps):
        midpoint = value + 0.5 * step * np.interp(value, knots, rates)
        value = np.clip(value + step * np.interp(midpoint, knots, rates), lo, hi)
    return value


def matrices(frame, meta, names, clock):
    ids, counts = np.unique(frame["feed_id"].to_numpy(), return_counts=True)
    if not np.array_equal(ids, meta["feed_id"].to_numpy()):
        raise ValueError("Feature rows lack matching feed metadata")
    relative = (meta["timestamp"].to_numpy().astype(np.float64) - REFERENCE_TIME) / SECONDS_PER_DAY
    time = np.repeat(relative, counts)
    raw = frame["f4"].to_numpy()
    if not np.isfinite(raw).all():
        raise ValueError("Expected finite values for the published f4 descriptor")
    lo, hi = clock["output_clip"]
    additive = np.clip(raw - time * clock["global_constant_daily_shift"], lo, hi)
    calibrated = nonlinear_f4(raw, -time, clock)
    base = np.column_stack([frame.select(pl.col(names).cast(pl.Float32)).to_numpy(), time]).astype(np.float32)
    starts = np.r_[0, np.cumsum(counts)[:-1]]

    def extra(value):
        mean = np.add.reduceat(value, starts) / counts
        return np.column_stack([base, value, value - np.repeat(mean, counts)]).astype(np.float32)

    return {"raw_time": base, "constant": extra(additive), "nonlinear": extra(calibrated)}, counts, relative


def evaluate(frame, metadata, predictions):
    reference = pl.read_parquet(ORIGINAL).sort(KEYS)
    labels = [*KEYS, "target"]
    if not frame.select(labels).equals(reference.select(labels)):
        raise ValueError("Official validation keys or labels differ")
    feed, item, y = (reference[key].to_numpy() for key in labels)
    r02 = ordinal(feed, item, reference["score"].to_numpy())
    scores = {"r02": per_feed_ndcg(feed, y, r02)[1]}
    for name, value in predictions.items():
        rank = ordinal(feed, item, value)
        scores[name] = per_feed_ndcg(feed, y, rank)[1]
        scores[f"blend_{name}"] = per_feed_ndcg(feed, y, ordinal(feed, item, 3 * r02 + rank))[1]
    meta_feeds, counts = np.unique(feed, return_counts=True)
    policy = pl.read_parquet(SID).join(metadata.select("feed_id"), on="feed_id", how="semi").sort("feed_id")
    if not np.array_equal(meta_feeds, policy["feed_id"].to_numpy()):
        raise ValueError("SID comparison must cover every evaluation feed")
    np.testing.assert_allclose(policy["r02"], scores["r02"], rtol=0, atol=1e-12)
    sid = (counts >= 51) & (counts <= 119)
    scores["sid"] = np.where(sid, policy["deployment_behavioral"].to_numpy(), scores["r02"])
    scores["preserve_sid_nonlinear"] = np.where(sid, scores["sid"], scores["blend_nonlinear"])
    early = metadata["timestamp"].to_numpy() <= TUNE_END
    users = metadata["user_id"].to_numpy()
    groups = np.where(users > 0, users, -1 - meta_feeds.astype(np.int64))
    contrasts = [
        ("nonlinear", "raw_time"), ("nonlinear", "constant"), ("nonlinear", "r02"),
        ("blend_nonlinear", "blend_constant"), ("blend_nonlinear", "r02"), ("preserve_sid_nonlinear", "sid"),
    ]
    return {
        name: {"feeds": int(mask.sum()), "ndcg": {k: float(v[mask].mean()) for k, v in scores.items()},
               "comparisons": {f"{a}_vs_{b}": paired_bootstrap((scores[a] - scores[b])[mask], groups[mask])
                               for a, b in contrasts}}
        for name, mask in (("early", early), ("late", ~early))
    }


def run(args):
    clock = json.loads(args.clock.read_text())
    raw = TMP / "neural-raw/train/impressions"
    feature = TMP / "prep-r01-output/features"
    sources = [p for p in sorted(raw.glob("*.parquet")) if (feature / "train" / p.name).is_file()]
    if len(sources) != 16:
        raise ValueError("Expected the same production shards as the vector boost experiment")
    training = pl.concat([pl.scan_parquet(p).sort(pl.col("feed_id").hash(seed=SEED), "feed_id").head(1024)
                          for p in sources])
    features = [feature / "train" / p.name for p in sources]
    names = [name for name in pl.read_parquet_schema(features[0]) if name not in EXCLUDED]
    train, train_meta = read_data(training, features, [*KEYS, "pos"], names)
    val_path = Path("/tmp/avito-model-plan/real_val/impressions")
    val = pl.scan_parquet(sorted(val_path.glob("*.parquet"))).filter(pl.col("timestamp") > FIT_END)
    held, held_meta = read_data(val, sorted((feature / "val").glob("*.parquet")), KEYS, names)
    if train_meta["timestamp"].max() >= held_meta["timestamp"].min() or len(held_meta) != 6880:
        raise ValueError("Expected independent chronological validation")
    x, sizes, train_times = matrices(train, train_meta, names, clock)
    y, _, held_times = matrices(held, held_meta, names, clock)
    params = {
        "objective": "lambdarank", "metric": "None", "lambdarank_truncation_level": 64,
        "lambdarank_position_bias_regularization": 1.0, "learning_rate": 0.08, "num_leaves": 31,
        "min_data_in_leaf": 200, "max_bin": 63, "force_col_wise": True,
        "seed": SEED, "num_threads": args.threads, "verbosity": -1, "deterministic": True,
    }
    labels, positions = train["target"].to_numpy(), np.searchsorted(POSITIONS, train["pos"].to_numpy())
    predictions = {}
    for name, matrix in x.items():
        dataset = lgb.Dataset(matrix, label=labels, group=sizes, position=positions.astype(np.int32),
                              categorical_feature=[names.index("category_id")])
        model = lgb.train(params, dataset, num_boost_round=ROUNDS)
        predictions[name] = model.predict(y[name], num_threads=args.threads)
        print(f"Fitted {name} on {len(sizes):,} feeds with {matrix.shape[1]} features", flush=True)
    return {
        "production_shards": [p.name for p in sources], "production_feeds": len(sizes),
        "production_candidates": len(train), "rounds": ROUNDS, "parameters": params,
        "reference_utc": REFERENCE_TIME, "clock_sha256": digest(args.clock),
        "production_elapsed_days": [float(train_times.min()), float(train_times.max())],
        "validation_elapsed_days": [float(held_times.min()), float(held_times.max())],
        "splits": evaluate(held, held_meta, predictions),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    opts = parser.parse_args()
    opts.output.write_text(json.dumps(run(opts), indent=2, allow_nan=False) + "\n")
