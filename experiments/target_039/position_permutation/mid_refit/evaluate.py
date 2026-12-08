"""Compare complete 51–119 feeds against the deployed SID branch on both temporal waves."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest, ordinal, paired_bootstrap, per_feed_ndcg
from experiments.target_039.position_permutation.refit import evaluate as previous
from experiments.target_039.position_permutation.refit.gate120 import evaluate as gate120

HERE = Path(__file__).resolve().parent
TEMPORAL_RANKS = Path("/mnt/c/Users/doly2/AppData/Local/Temp/avito-position-refit-20261120/temporal-7533")
CONTRASTS = (("selected", "incumbent"), ("matched", "incumbent"), ("selected", "matched"))


def load_rank(path, expected_sha, feed, sorted_ranks):
    if digest(path) != expected_sha:
        raise ValueError(f"Prediction archive differs from receipt: {path}")
    with np.load(path, allow_pickle=False) as archive:
        rank = archive["rank"]
    if rank.shape != feed.shape or rank.dtype != np.uint16:
        raise ValueError(f"Invalid candidate ranks in {path}")
    np.testing.assert_array_equal(rank[np.lexsort((rank, feed))], sorted_ranks)
    return rank


def reference():
    base, meta, base_seeds, hashes = previous.load_archive()
    sid = gate120.load_sid(base, meta, base_seeds, hashes)
    feed, item = (base[k].to_numpy() for k in previous.KEYS)
    sizes = meta["size"].to_numpy()
    sorted_ranks = np.arange(len(feed)) + 1 - np.repeat(np.cumsum(sizes) - sizes, sizes)
    middle_rows = np.repeat((sizes >= 51) & (sizes <= 119), sizes)
    prior = json.loads((gate120.HERE / "results.json").read_text())
    temporal = json.loads((gate120.HERE / "temporal_training.json").read_text())
    long_keys = previous.HERE / "outputs/keys.parquet"
    assert digest(long_keys) == prior["hashes"]["output_keys"]
    assert pl.read_parquet(long_keys).select(pl.col(previous.KEYS).cast(pl.Int64)).equals(base.select(previous.KEYS))
    long_ranks, short_ranks = [], []
    for seed in previous.SEEDS:
        path = previous.HERE / f"outputs/selected-{seed}.npz"
        long_ranks.append(load_rank(path, prior["hashes"][f"selected_{seed}"], feed, sorted_ranks))
        path = TEMPORAL_RANKS / f"rank-{seed}.npz"
        short_ranks.append(load_rank(path, temporal["runs"][str(seed)]["rank_sha256"], feed, sorted_ranks))
    short = ordinal(feed, item, np.mean(short_ranks, axis=0))
    long = ordinal(feed, item, np.mean(long_ranks, axis=0))
    incumbent = np.where(middle_rows, sid, np.where(np.repeat(sizes >= 120, sizes), long, short))
    ids, scores = per_feed_ndcg(feed, base["target"].to_numpy(), incumbent)
    path = gate120.HERE / "per_feed.parquet"
    assert digest(path) == prior["hashes"]["per_feed"]
    archived = pl.read_parquet(path).sort("feed_id")
    np.testing.assert_array_equal(ids, archived["feed_id"])
    np.testing.assert_allclose(scores, archived["temporal_gate"], atol=1e-12, rtol=0)
    return base, meta, base_seeds, incumbent, sorted_ranks, middle_rows, hashes


def score_wave(base, per_feed, scores, row_mask, feed_mask, scorer):
    subset = base.filter(row_mask).select("feed_id", "target")
    part = per_feed.filter(feed_mask)
    means = {}
    for arm, ranks in scores.items():
        official = scorer(subset.with_columns(pl.Series("score", ranks[row_mask], dtype=pl.Float32)))
        means[arm] = part[arm].mean()
        assert official["groups"] == len(part) and official["independent_numpy_check"] == "passed"
        np.testing.assert_allclose(means[arm], official["ndcg"], atol=1e-12, rtol=0)
    differences = {}
    for arm, ref in CONTRASTS:
        delta = (part[arm] - part[ref]).to_numpy().copy()
        delta[np.abs(delta) < 1e-14] = 0
        stats = paired_bootstrap(delta, part["user_cluster"].to_numpy())
        stats["unchanged_feeds"] = len(part) - stats["improved_feeds"] - stats["degraded_feeds"]
        differences[f"{arm}_minus_{ref}"] = stats
    return {"feeds": len(part), "candidates": len(subset), "positives": subset["target"].sum(),
            "ndcg": means, "comparisons": differences}


def run(directory, reference_only):
    base, meta, base_seeds, incumbent, sorted_ranks, mid, hashes = reference()
    sizes = meta["size"].to_numpy()
    middle_feeds = (sizes >= 51) & (sizes <= 119)
    feed, item = (base[k].to_numpy() for k in previous.KEYS)
    labels = base["target"].to_numpy()
    scorer = previous.official_scorer()
    scores = {"incumbent": incumbent}
    seed_scores = {}
    if not reference_only:
        audit_path = HERE / "training_audit.json"
        audit = json.loads(audit_path.read_text())
        cohort = json.loads((HERE / "cohort.json").read_text())
        assert audit["pairs_sha256"] == cohort["pairs_sha256"] == digest(HERE / "pairs.parquet")
        assert audit["held_candidates"] == len(base)
        for seed in previous.SEEDS:
            assert audit["models"][f"selected-{seed}"]["plan_sha256"] == audit["models"][f"matched-{seed}"]["plan_sha256"]
        hashes["paired_training_audit"] = digest(audit_path)
        keys_path = directory / "keys.parquet"
        assert pl.read_parquet(keys_path).select(pl.col(previous.KEYS).cast(pl.Int64)).equals(base.select(previous.KEYS))
        hashes["candidate_keys"] = digest(keys_path)
        assert hashes["candidate_keys"] == audit["keys_sha256"]
        for arm in ("selected", "matched"):
            ranks = []
            for seed in previous.SEEDS:
                path = directory / f"{arm}-{seed}.npz"
                receipt = json.loads((directory / f"training-{seed}-{arm}.json").read_text())
                assert receipt == audit["models"][f"{arm}-{seed}"]
                assert (receipt["seed"], receipt["arm"], receipt["feeds"]) == (seed, arm, cohort["cohort"]["selected"])
                assert receipt["baseline_sha256"] == hashes[f"checkpoint_{seed}"]
                hashes[f"{arm}_{seed}"] = receipt["rank_sha256"]
                rank = load_rank(path, receipt["rank_sha256"], feed, sorted_ranks)
                ranks.append(rank)
                seed_scores[f"{arm}_{seed}"] = rank
            ensemble = ordinal(feed, item, np.mean(ranks, axis=0))
            scores[arm] = np.where(mid, ensemble, incumbent)
        seed_scores.update({f"original_{seed}": rank for seed, rank in base_seeds.items()})
    per = meta
    for name, rank in {**scores, **seed_scores}.items():
        ids, values = per_feed_ndcg(feed, labels, rank)
        np.testing.assert_array_equal(ids, meta["feed_id"])
        per = per.with_columns(pl.Series(name, values))
    waves = {}
    for name, early in (("early", True), ("late", False)):
        wave = meta["tuning"].to_numpy() == early
        rows = base["tuning"].to_numpy() == early
        if reference_only:
            for mask in (rows, rows & mid):
                metrics = scorer(base.filter(mask).with_columns(pl.Series("score", incumbent[mask])))
                print(name, metrics["groups"], metrics["rows"], metrics["ndcg"], flush=True)
            continue
        all_feeds = score_wave(base, per, scores, rows, wave, scorer)
        segment = score_wave(base, per, scores, rows & mid, wave & middle_feeds, scorer)
        for key, stats in segment["comparisons"].items():
            overall = all_feeds["comparisons"][key]
            np.testing.assert_allclose(overall["delta_ndcg"], stats["delta_ndcg"] * segment["feeds"] / all_feeds["feeds"],
                                       atol=1e-14, rtol=0)
            assert (stats["improved_feeds"], stats["degraded_feeds"]) == (overall["improved_feeds"], overall["degraded_feeds"])
        by_seed = per.filter(wave & middle_feeds).select(seed_scores.keys()).mean().row(0, named=True)
        waves[name] = {"all": all_feeds, "segment": segment, "individual_seed_segment_ndcg": by_seed}
        print(name, all_feeds["ndcg"], segment["ndcg"], flush=True)
    if reference_only:
        return
    out = HERE / "per_feed.parquet"
    tmp = out.with_suffix(".partial")
    per.write_parquet(tmp, compression="zstd")
    tmp.replace(out)
    hashes.update(per_feed=digest(out), official_evaluator=previous.METRIC_HASH, evaluator=digest(__file__))
    result = {"metric": "Full binary NDCG, equally weighted by feed, official scorer checked for all contrasts.",
              "middle": "Inclusive 51–119 candidates; both alternatives fully replace the genuine deployed SID blend.",
              "unchanged_branches": "Prior selected refit above 119, temporal refit replica below 51. The all-feed delta "
                                    "is independent of the unchanged reference; absolute all-feed scores use the replica.",
              "seeds": previous.SEEDS, "waves": waves, "hashes": hashes}
    out = HERE / "results.json"
    tmp = out.with_suffix(".partial")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", type=Path, default=HERE / "ranks")
    parser.add_argument("--verify-reference", action="store_true")
    args = parser.parse_args()
    run(args.ranks, args.verify_reference)
