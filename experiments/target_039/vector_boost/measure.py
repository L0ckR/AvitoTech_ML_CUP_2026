"""Test whether nonlinear splits on item/user embeddings complement r02."""

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments/neural_fulltrain_20261117")]
from compare import checked_scores, digest, ordinal, paired_bootstrap, per_feed_ndcg

TMP = Path("/tmp/avito-ml-cup-2026")
ORIGINAL = Path("/tmp/avito-fulltrain/results/train-r02/ensemble-validation.parquet")
SID = ROOT / "solution/sid-next-item-20261118/per_feed.parquet"
SEED = 20261119
FIT_END = 1790110848
TUNE_END = 1790233728
KEYS = ["feed_id", "item_id"]
INDEX = "item_id__embedding_idx"
EXCLUDED = {*KEYS, "target", "timestamp", "user_id", "pos"}
POSITIONS = [0, 2, 4, 9, 19, 39, 79, 159]
ROUNDS = (32, 64, 96)


def memmap(root):
    folder = root / "item_embeddings"
    if not folder.is_dir():
        folder = root
    meta = json.loads((folder / "data.meta").read_text())
    return np.memmap(folder / "data.memmap", dtype=meta["dtype"], mode="r",
                     shape=tuple(meta["shape"]), order=meta.get("order", "C"))


def read_data(impressions, feature_files, keys, features):
    items = ["item_id", INDEX, "target"]
    if "pos" in keys:
        items.append("pos")
    meta = impressions.select("feed_id", "user_id", "user_embedding", "timestamp")
    both = (
        impressions.select("feed_id", *items).explode(items)
        .join(pl.scan_parquet(feature_files).select(*keys, *features, pl.col("target").alias("feature_target")),
              on=keys, how="left", validate="1:1")
        .sort(keys).collect()
    )
    if not both["target"].equals(both["feature_target"]):
        raise ValueError("Precomputed features do not match official occurrences and labels")
    return both.drop("feature_target"), meta.collect().sort("feed_id")


def build_matrix(rows, meta, values, names):
    feed_ids, counts = np.unique(rows["feed_id"].to_numpy(), return_counts=True)
    if not np.array_equal(feed_ids, meta["feed_id"].to_numpy()):
        raise ValueError("Feed membership differs between candidates and user vectors")
    users = np.asarray(meta["user_embedding"].to_list(), dtype=np.float32)
    indexes = rows[INDEX].to_numpy()
    if np.any(indexes < -1) or np.any(indexes >= len(values)):
        raise ValueError("Item embedding index out of bounds")
    size = values.shape[1]
    base = rows.select(pl.col(names).cast(pl.Float32)).to_numpy(order="c")
    augmented = np.empty((len(rows), base.shape[1] + 3 * size), np.float32)
    augmented[:, :base.shape[1]] = base
    user_norm = np.maximum(np.linalg.norm(users, axis=1, keepdims=True), 1e-12)
    users /= user_norm
    mapping = np.repeat(np.arange(len(meta)), counts)
    n = len(names)
    for begin in range(0, len(rows), 65536):
        batch = slice(begin, begin + 65536)
        selected = indexes[batch]
        items = values[np.maximum(selected, 0)].astype(np.float32)
        items[selected == -1] = 0
        items /= np.maximum(np.linalg.norm(items, axis=1, keepdims=True), 1e-12)
        profile = users[mapping[batch]]
        augmented[batch, n:n + size] = items
        augmented[batch, n + size:n + 2 * size] = profile
        augmented[batch, n + 2 * size:] = items * profile
    return base, augmented, counts


def process(args):
    raw_train = args.train / "impressions"
    feature_train = args.features / "train"
    files = [p for p in sorted(raw_train.glob("*.parquet")) if (feature_train / p.name).is_file()]
    if len(files) != 16:
        raise ValueError(f"Expected the 16 local production shards and features, found {len(files)}")
    training = pl.concat([
        pl.scan_parquet(path).sort(pl.col("feed_id").hash(seed=SEED), "feed_id").head(args.feeds_per_shard)
        for path in files
    ])
    names = [name for name in pl.read_parquet_schema(feature_train / files[0].name) if name not in EXCLUDED]
    train_rows, train_meta = read_data(training, [feature_train / p.name for p in files], [*KEYS, "pos"], names)
    eval_raw = pl.scan_parquet(sorted((args.val / "impressions").glob("*.parquet"))).filter(
        pl.col("timestamp") > FIT_END
    )
    evaluation, eval_meta = read_data(
        eval_raw, sorted((args.features / "val").glob("*.parquet")), KEYS, names,
    )
    if train_meta["timestamp"].max() >= eval_meta["timestamp"].min() or len(eval_meta) != 6880:
        raise ValueError("Expected disjoint production and fixed validation periods")
    print(f"Matched {len(train_rows):,} production and {len(evaluation):,} validation rows", flush=True)

    reference = checked_scores(args.original)
    if not reference.select(KEYS).equals(evaluation.select(pl.col(KEYS).cast(pl.Int64))):
        raise ValueError("Official and archived validation keys differ")
    official_reference = pl.read_parquet(args.original).sort(KEYS)
    if not official_reference["target"].equals(evaluation["target"]):
        raise ValueError("Official and archived validation labels differ")
    baseline = reference["score"].to_numpy()
    y = evaluation["target"].to_numpy()
    feed, item = (evaluation[key].to_numpy() for key in KEYS)
    r02_rank = ordinal(feed, item, baseline)
    r02 = per_feed_ndcg(feed, y, r02_rank)[1]
    early = eval_meta["timestamp"].to_numpy() <= TUNE_END
    sid = pl.read_parquet(args.sid).select("feed_id", "r02", "deployment_behavioral").join(
        eval_meta.select("feed_id"), on="feed_id", how="semi"
    ).sort("feed_id")
    if not sid["feed_id"].equals(eval_meta["feed_id"]):
        raise ValueError("SID baseline keys differ")
    np.testing.assert_allclose(r02, sid["r02"].to_numpy(), atol=1e-12, rtol=0)
    user = eval_meta["user_id"].to_numpy()
    groups = np.where(user > 0, user, -1 - eval_meta["feed_id"].to_numpy().astype(np.int64))

    base, extended, counts = build_matrix(train_rows, train_meta, memmap(args.train), names)
    eval_base, eval_extended, eval_counts = build_matrix(evaluation, eval_meta, memmap(args.val), names)
    fit_target = train_rows["target"].to_numpy()
    position = np.searchsorted(POSITIONS, train_rows["pos"].to_numpy()).astype(np.int32)
    params = {
        "objective": "lambdarank", "metric": "None", "lambdarank_truncation_level": 64,
        "lambdarank_position_bias_regularization": 1.0, "learning_rate": 0.08, "num_leaves": 31,
        "min_data_in_leaf": 200, "max_bin": 63, "force_col_wise": True,
        "seed": SEED, "num_threads": args.threads, "verbosity": -1, "deterministic": True,
    }
    variants = {}
    for arm, design, holdout in (("control", base, eval_base), ("vectors", extended, eval_extended)):
        print(f"Fit {arm} on {len(train_meta):,} feeds and {design.shape[0]:,} candidates "
              f"with {design.shape[1]} features", flush=True)
        dataset = lgb.Dataset(design, label=fit_target, group=counts, position=position,
                              categorical_feature=[names.index("category_id")])
        def progress(env):
            if env.iteration + 1 in ROUNDS:
                print(f"{arm} iteration {env.iteration + 1}/{ROUNDS[-1]}", flush=True)
        learner = lgb.train(params, dataset, num_boost_round=ROUNDS[-1], callbacks=[progress])
        variants[arm] = {}
        for step in ROUNDS:
            score = learner.predict(holdout, num_iteration=step, num_threads=args.threads)
            rank = ordinal(feed, item, score)
            ndcg = per_feed_ndcg(feed, y, rank)[1]
            ensemble = ordinal(feed, item, 3.0 * r02_rank + rank)
            variants[arm][step] = (ndcg, per_feed_ndcg(feed, y, ensemble)[1])

    chosen = max(ROUNDS, key=lambda step: np.mean([variants[arm][step][0][early].mean() for arm in variants]))
    control, control_blend = variants["control"][chosen]
    vector, vector_blend = variants["vectors"][chosen]
    sid_active = (51 <= eval_counts) & (eval_counts <= 119)
    incumbent = np.where(sid_active, sid["deployment_behavioral"].to_numpy(), r02)
    vector_preserve = np.where(sid_active, incumbent, vector_blend)
    splits = {}
    for wave, mask in (("early", early), ("late", ~early)):
        metrics = {
            "r02": r02, "sid_incumbent": incumbent, "control": control, "vectors": vector,
            "control_blend": control_blend, "vector_blend": vector_blend, "vector_preserve_sid": vector_preserve,
        }
        pairs = (("vectors", "control"), ("vector_blend", "control_blend"),
                 ("vector_blend", "r02"), ("vector_preserve_sid", "sid_incumbent"))
        splits[wave] = {
            "feeds": int(mask.sum()), "ndcg": {name: float(values[mask].mean()) for name, values in metrics.items()},
            "comparisons": {f"{a}_vs_{b}": paired_bootstrap((metrics[a] - metrics[b])[mask], groups[mask])
                            for a, b in pairs},
        }
    return {
        "training_shards": [p.name for p in files], "training_feeds": len(train_meta), "training_rows": len(train_rows),
        "common_features": names, "extra_features": int(extended.shape[1] - len(names)), "seed": SEED,
        "parameters": params, "selected_rounds": chosen, "rounds_tested": list(ROUNDS),
        "archive_sha256": digest(args.original), "splits": splits,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train", type=Path, default=TMP / "neural-raw/train")
    cli.add_argument("--val", type=Path, default=Path("/tmp/avito-model-plan/real_val"))
    cli.add_argument("--features", type=Path, default=TMP / "prep-r01-output/features")
    cli.add_argument("--original", type=Path, default=ORIGINAL)
    cli.add_argument("--sid", type=Path, default=SID)
    cli.add_argument("--feeds-per-shard", type=int, default=1024)
    cli.add_argument("--threads", type=int, default=6)
    cli.add_argument("--output", type=Path, required=True)
    opts = cli.parse_args()
    opts.output.write_text(json.dumps(process(opts), indent=2, allow_nan=False) + "\n")
