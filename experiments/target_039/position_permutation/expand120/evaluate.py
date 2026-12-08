"""Compare expanded refits on the exact long feeds served by the public incumbent."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest, ordinal, per_feed_ndcg
from experiments.target_039.position_permutation.mid_refit import evaluate as deployed
from experiments.target_039.position_permutation.refit import evaluate as old


HERE = Path(__file__).resolve().parent
KEYS = old.KEYS
ARMS = ("selected", "matched")
SLICES = (("early", True, 2069, 639), ("late", False, 4811, 1487))


def load_models(base, incumbent, sizes, sorted_ranks, hashes):
    directory = HERE / "ranks"
    audit_file = HERE / "training_audit.json"
    audit = json.loads(audit_file.read_text())
    hashes["training_audit"] = digest(audit_file)
    pairs = HERE / "pairs.parquet"
    hashes["pairs"] = digest(pairs)
    count = pl.scan_parquet(pairs).select(pl.len()).collect().item()
    if count <= 19223 or audit["pairs_sha256"] != hashes["pairs"]:
        raise ValueError("Expected a larger paired roster and its authenticated training record")
    keys_path = directory / "keys.parquet"
    hashes["keys"] = digest(keys_path)
    keys = pl.read_parquet(keys_path).select(pl.col(KEYS).cast(pl.Int64))
    if (hashes["keys"] != audit["keys_sha256"] or audit["held_candidates"] != len(base)
            or not keys.equals(base.select(KEYS))):
        raise ValueError("New predictions do not match the archived official keys in order")
    feed, item = (keys[k].to_numpy() for k in KEYS)
    rows = np.repeat(sizes >= 120, sizes)
    scores, by_seed = {"incumbent": incumbent}, {}
    for seed in old.SEEDS:
        records = [audit["models"][f"{arm}-{seed}"] for arm in ARMS]
        if any(records[0][k] != records[1][k] for k in ("plan_sha256", "steps", "feeds", "baseline_sha256")):
            raise ValueError("Selected and matched training did not use the same budget and anchor")
        if records[0]["baseline_sha256"] != hashes[f"checkpoint_{seed}"]:
            raise ValueError("The training anchor differs from the initial model of the 64-shard runs")
        for arm, record in zip(ARMS, records, strict=True):
            if record["feeds"] != count or record["paired_feed_sha256"] != hashes["pairs"]:
                raise ValueError("The saved model does not describe the paired roster")
            name = f"{arm}-{seed}"
            hashes[name] = record["rank_sha256"]
            by_seed[name] = deployed.load_rank(directory / f"{name}.npz", hashes[name], feed, sorted_ranks)
    for arm in ARMS:
        raw = sum(by_seed[f"{arm}-{seed}"].astype(np.int32) for seed in old.SEEDS)
        rank = ordinal(feed, item, raw)
        # A second implementation checks the tie policy and the direction of the final exported ranks.
        ordered = keys.with_columns(pl.Series("summed_rank", raw)).sort(
            ["feed_id", "summed_rank", "item_id"], descending=[False, True, False])
        replay = (ordered.with_columns(pl.col("item_id").cum_count(reverse=True).over("feed_id").alias("rank"))
                  .sort(KEYS)["rank"].to_numpy())
        np.testing.assert_array_equal(rank, replay)
        scores[arm] = np.where(rows, rank, incumbent)
    return scores, by_seed


def main(reference_only=False):
    base, meta, _, incumbent, sorted_ranks, _, hashes = deployed.reference()
    sizes = meta["size"].to_numpy()
    eligible = sizes >= 120
    rows = np.repeat(eligible, sizes)
    scorer = old.official_scorer()
    scores, by_seed = ({"incumbent": incumbent}, {}) if reference_only else load_models(
        base, incumbent, sizes, sorted_ranks, hashes)
    per = meta
    for name, score in {**scores, **by_seed}.items():
        ids, values = per_feed_ndcg(base["feed_id"].to_numpy(), base["target"].to_numpy(), score)
        np.testing.assert_array_equal(ids, meta["feed_id"])
        per = per.with_columns(pl.Series(name, values))
    results = {}
    for label, early, n_all, n_long in SLICES:
        row_mask = base["tuning"].to_numpy() == early
        feed_mask = meta["tuning"].to_numpy() == early
        if feed_mask.sum() != n_all or (eligible & feed_mask).sum() != n_long:
            raise ValueError("Unexpected evaluation split")
        if reference_only:
            for which in (row_mask, row_mask & rows):
                subset = base.filter(which).select("feed_id", "target").with_columns(pl.Series("score", incumbent[which]))
                metrics = scorer(subset)
                print(label, metrics["groups"], metrics["rows"], metrics["ndcg"], flush=True)
            continue
        all_scores = deployed.score_wave(base, per, scores, row_mask, feed_mask, scorer)
        segment = deployed.score_wave(base, per, scores, row_mask & rows, feed_mask & eligible, scorer)
        for arm in ARMS:
            np.testing.assert_array_equal(scores[arm][~rows], incumbent[~rows])
        for contrast, value in segment["comparisons"].items():
            other = all_scores["comparisons"][contrast]
            np.testing.assert_allclose(other["delta_ndcg"], value["delta_ndcg"] * n_long / n_all, atol=1e-14, rtol=0)
            for k in ("improved_feeds", "degraded_feeds"):
                assert other[k] == value[k]
        results[label] = {"all": all_scores, "segment": segment,
                          "long_ndcg_by_seed": per.filter(feed_mask & eligible).select(by_seed.keys()).mean().to_dicts()[0]}
        print(label, segment["ndcg"], all_scores["ndcg"], flush=True)
    if reference_only:
        return
    output = HERE / "per_feed.parquet"
    tmp = output.with_suffix(".partial")
    per.write_parquet(tmp, compression="zstd")
    tmp.replace(output)
    hashes.update(per_feed=digest(output), official_scorer=old.METRIC_HASH, evaluation_source=digest(__file__))
    report = {"metric": "Full binary NDCG, mean equally weighted over whole feeds",
              "gate": "Change the ensemble only at 120 or more candidates, including feeds of exactly 120",
              "references": "Existing selected 19223-feed three-seed rank ensemble on 120+, archived SID at 51..119, "
                            "temporal antecedent of the public refit below 51. All deltas are independent of the latter.",
              "seeds": old.SEEDS, "waves": results, "hashes": hashes}
    out = HERE / "results.json"
    temp = out.with_suffix(".partial")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-reference", action="store_true")
    main(parser.parse_args().verify_reference)
