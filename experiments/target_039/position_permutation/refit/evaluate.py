"""Replay the three equally weighted r02 seeds on complete official validation feeds."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import (
    KEYS, SEEDS, checked_scores, digest, independent_ensemble, ordinal,
    paired_bootstrap, per_feed_ndcg, verify_official_labels,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
R02 = ROOT / "solution/history-neural-fulltrain-r02"
SEED_ARCHIVE = Path("/tmp/avito-fulltrain/results/train-r02")
RAW_VAL = Path("/tmp/avito-model-plan/real_val")
OFFICIAL = Path("/tmp/avito-ml-cup-2026/baseline/calculate_metrics.py")
R02_HASH = "a6c4710d306f0e4798ce70d7bab35a5c55e2194bef5a8adc0e52578e839d95db"
METRIC_HASH = "f4d726d406abaff73ec90d3d7579d4132cea1c103465b4d85cc44973875a82ec"
ARMS = ("start", "selected", "matched")
CONTRASTS = (("selected", "r02"), ("matched", "r02"), ("selected", "matched"),
             ("start", "r02"), ("selected", "start"), ("matched", "start"))


def load_archive():
    path = R02 / "ensemble-validation.parquet"
    assert digest(path) == R02_HASH
    base = checked_scores(path, labels=True)
    assert len(base) == 662210
    verify_official_labels(base, RAW_VAL)
    meta = (pl.scan_parquet(str(RAW_VAL / "impressions/*.parquet"))
            .filter(pl.col("timestamp") > 1790110848)
            .select(pl.col("feed_id").cast(pl.Int64), "timestamp", "user_id",
                    pl.col("item_id").list.len().alias("size"))
            .with_columns((pl.col("timestamp") <= 1790233728).alias("tuning"))
            .with_columns(pl.when(pl.col("user_id") > 0).then(pl.col("user_id").cast(pl.Int64))
                          .otherwise(-pl.col("feed_id") - 1).alias("user_cluster"))
            .sort("feed_id").collect())
    assert len(meta) == 6880 and meta["tuning"].sum() == 2069
    assert meta.select("feed_id", "tuning", "size").equals(
        base.group_by("feed_id", "tuning").len("size").select("feed_id", "tuning", "size").sort("feed_id"))
    frames, hashes = [], {"r02": R02_HASH}
    for seed in SEEDS:
        seed_file = SEED_ARCHIVE / f"seed-{seed}/validation_predictions.parquet"
        frames.append(checked_scores(seed_file, base, labels=True))
        hashes[f"archived_seed_{seed}"] = digest(seed_file)
        weights = R02 / f"seed-{seed}/model.pt"
        hashes[f"checkpoint_{seed}"] = digest(weights)
        assert hashes[f"checkpoint_{seed}"] == digest(SEED_ARCHIVE / f"seed-{seed}/model.pt")
    base_ranks = base["score"].to_numpy()
    np.testing.assert_array_equal(independent_ensemble(frames), base_ranks)
    feed, item = (base[c].to_numpy() for c in KEYS)
    seed_ranks = {seed: ordinal(feed, item, frame["score"].to_numpy()).astype(np.uint16)
                  for seed, frame in zip(SEEDS, frames, strict=True)}
    return base, meta, seed_ranks, hashes


def official_scorer():
    if digest(OFFICIAL) != METRIC_HASH:
        raise ValueError("Expected unmodified competition evaluator")
    spec = importlib.util.spec_from_file_location("released_ndcg_scorer", OFFICIAL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.metrics


def load_ranks(directory, base, meta, archived, hashes):
    keys_path = directory / "keys.parquet"
    keys = pl.read_parquet(keys_path).select(pl.col(KEYS).cast(pl.Int64))
    if not keys.equals(base.select(KEYS)):
        raise ValueError("Frozen row order or candidate keys differ from r02")
    hashes["output_keys"] = digest(keys_path)
    feed, item = (keys[col].to_numpy() for col in KEYS)
    sizes = meta["size"].to_numpy()
    end_ranks = np.repeat(sizes, sizes)
    _, starts = np.unique(feed, return_index=True)
    expected_sorted = np.arange(len(keys)) - np.repeat(starts, sizes) + 1
    scores = {"r02": base["score"].to_numpy()}
    per_seed = {}
    agreement = {}
    for arm in ARMS:
        stack = []
        for seed in SEEDS:
            input_path = directory / f"{arm}-{seed}.npz"
            with np.load(input_path, allow_pickle=False) as packed:
                rank = packed["rank"]
            if rank.dtype != np.uint16 or rank.shape != (len(keys),):
                raise ValueError(f"Invalid rank shape or type in {input_path}")
            sort_rows = np.lexsort((rank, feed))
            np.testing.assert_array_equal(rank[sort_rows], expected_sorted)
            hashes[f"{arm}_{seed}"] = digest(input_path)
            per_seed[f"{arm}_{seed}"] = rank
            if arm == "start":
                agreement[f"seed_{seed}"] = {
                    "changed_rows": int((rank != archived[seed]).sum()),
                    "changed_top1_feeds": int(((rank == end_ranks) & (rank != archived[seed])).sum()),
                }
            stack.append(rank)
        scores[arm] = ordinal(feed, item, np.asarray(stack, dtype=np.float64).mean(axis=0))
    agreement["ensemble"] = {
        "changed_rows": int((scores["start"] != scores["r02"]).sum()),
        "changed_top1_feeds": int(((scores["start"] == end_ranks) & (scores["start"] != scores["r02"])).sum()),
    }
    return scores, per_seed, agreement


def audit_training(directory, hashes):
    pair_hash = digest(HERE / "pairs.parquet")
    plans = {}
    for seed in SEEDS:
        pair = []
        for arm in ("selected", "matched"):
            manifest = directory / f"training-{seed}-{arm}.json"
            run = json.loads(manifest.read_text())
            if (run["seed"], run["arm"], run["steps"], run["feeds"]) != (seed, arm, 301, 19223):
                raise ValueError(f"Incomplete fine-tuning run: {manifest}")
            if run["rank_sha256"] != hashes[f"{arm}_{seed}"] or run["baseline_sha256"] != hashes[f"checkpoint_{seed}"]:
                raise ValueError(f"Changed starting checkpoint or held predictions: {manifest}")
            if run["matched_feeds_sha256"] != pair_hash or run["weight_sha256"] != digest(run["weights"]):
                raise ValueError(f"Changed matched feeds or output weights: {manifest}")
            pair.append({k: run[k] for k in ("plan_sha256", "batch", "microbatch", "lr", "decay", "objective")})
            hashes[f"{arm}_{seed}_manifest"] = digest(manifest)
        if pair[0] != pair[1]:
            raise ValueError(f"Different batches or optimization settings for the two arms of seed {seed}")
        plans[str(seed)] = pair[0]
    hashes["pairs"] = pair_hash
    return plans


def run(directory, archive_only=False):
    base, meta, archive, hashes = load_archive()
    official = official_scorer()
    flags = base["tuning"].to_numpy()
    feed, target = (base[c].to_numpy() for c in ("feed_id", "target"))
    campaign = json.loads((R02 / "campaign.json").read_text())
    if archive_only:
        for wave, mask in (("tuning", flags), ("late", ~flags)):
            score = official(base.filter(mask))["ndcg"]
            np.testing.assert_allclose(score, campaign["ensemble"][wave]["ndcg"], atol=1e-12, rtol=0)
            print(wave, score)
        return
    scores, seed_ranks, agreement = load_ranks(directory, base, meta, archive, hashes)
    plans = audit_training(directory, hashes)
    seed_ranks.update({f"archived_{seed}": rank for seed, rank in archive.items()})
    quality = {}
    for name, score in {**scores, **seed_ranks}.items():
        ids, ndcg = per_feed_ndcg(feed, target, score)
        np.testing.assert_array_equal(ids, meta["feed_id"].to_numpy())
        quality[name] = ndcg
    per = meta.with_columns([pl.Series(name, v) for name, v in quality.items()])
    waves = {}
    for wave, early in (("early", True), ("late", False)):
        part = per.filter(pl.col("tuning") == early)
        rows = flags == early
        subset = base.filter(rows).select("feed_id", "target")
        means = {name: float(part[name].mean()) for name in quality}
        for name, score in scores.items():
            metrics = official(subset.with_columns(pl.Series("score", score[rows])))
            assert metrics["independent_numpy_check"] == "passed"
            np.testing.assert_allclose(metrics["ndcg"], means[name], atol=1e-12, rtol=0)
        np.testing.assert_allclose(means["r02"], campaign["ensemble"]["tuning" if early else "late"]["ndcg"],
                                   atol=1e-12, rtol=0)
        comparisons = {}
        for better, control in CONTRASTS:
            diff = (part[better] - part[control]).to_numpy().copy()
            diff[np.abs(diff) < 1e-14] = 0.0
            comparisons[f"{better}_minus_{control}"] = paired_bootstrap(diff, part["user_cluster"].to_numpy())
        length_diagnostic = {}
        for label, use in (("below_120", part["size"] < 120), ("at_least_120", part["size"] >= 120)):
            group = part.filter(use)
            arm_means = {name: group[name].mean() for name in scores}
            length_diagnostic[label] = {"feeds": len(group), "ndcg": arm_means,
                                        "selected_minus_r02": arm_means["selected"] - arm_means["r02"],
                                        "selected_minus_matched": arm_means["selected"] - arm_means["matched"]}
        waves[wave] = {"feeds": len(part), "candidates": len(subset), "positives": subset["target"].sum(),
                       "ndcg": means, "contrasts": comparisons, "length_diagnostic": length_diagnostic}
    per_path = HERE / "per_feed.parquet"
    partial = per_path.with_suffix(".partial")
    per.write_parquet(partial, compression="zstd")
    partial.replace(per_path)
    hashes.update(official_evaluator=METRIC_HASH, evaluator=digest(__file__), per_feed=digest(per_path))
    report = {
        "metric": "Unweighted mean of full NDCG per feed. Verified against the published competition script.",
        "seeds": SEEDS,
        "ensemble": "Mean within-feed rank across all three seeds, tie break by ascending item ID.",
        "baseline_rank_replay": "Reconstruction from the three archived validation files matched all 662210 rows.",
        "local_start_vs_archived": agreement,
        "matched_training_plans": plans,
        "intervals": "Paired user-cluster percentile bootstrap, conditional on the fitted models and the observed days.",
        "waves": waves, "hashes": hashes,
    }
    out = HERE / "results.json"
    temp = out.with_suffix(".partial")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(out)
    for wave, stats in waves.items():
        print(wave, {arm: stats["ndcg"][arm] for arm in scores})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-dir", type=Path, default=HERE / "outputs")
    parser.add_argument("--verify-archive", action="store_true")
    args = parser.parse_args()
    run(args.predictions_dir, args.verify_archive)
