"""Replay the fixed deployment weights from downloaded raw scores with Polars."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluate import ranking_metrics

KEYS = ["feed_id", "item_id"]
ARMS = ("behavioral", "shuffled", "rank_only")


def ranks(frame):
    ordered = frame.sort(
        [*KEYS[:1], "score", KEYS[1]], descending=[False, True, False]
    ).with_columns(
        (pl.len().over("feed_id") + 1 - pl.col("item_id").cum_count().over("feed_id"))
        .cast(pl.Int32)
        .alias("ordinal")
    )
    return ordered.sort(KEYS)["ordinal"].to_numpy()


def read_scores(path, keys):
    columns = keys.columns
    data = pl.read_parquet(path, columns=[*columns, "score"]).sort(KEYS)
    if not data.select(columns).equals(keys):
        raise ValueError(f"Candidate keys or labels disagree in {path}")
    if data["score"].null_count() or not data["score"].is_finite().all():
        raise ValueError(f"Invalid scores in {path}")
    return data


def arm_folder(runs, arm, seed):
    return runs / arm / f"seed-{seed}"


def verify_split(args, test):
    name = "submission.parquet" if test else "validation_predictions.parquet"
    if test:
        keys = pl.read_parquet(args.template, columns=KEYS).sort(KEYS)
    else:
        official = pl.scan_parquet(sorted(args.val.glob("*.parquet")))
        keys = (
            official.filter(pl.col("timestamp") > 1790110848)
            .select(
                *KEYS, "target", (pl.col("timestamp") <= 1790233728).alias("tuning")
            )
            .explode("item_id", "target")
            .sort(KEYS)
            .collect()
        )
    expected = (2904806, 28595) if test else (662210, 6880)
    if (len(keys), keys["feed_id"].n_unique()) != expected or keys.select(
        pl.struct(KEYS).n_unique()
    ).item() != len(keys):
        raise ValueError("Official key counts differ")
    pair_keys = keys.select(KEYS)
    old = sum(
        ranks(read_scores(args.main / f"seed-{seed}" / name, keys))
        for seed in (666, 42, 2026)
    )
    old_ref = "submission-ensemble.parquet" if test else "ensemble-validation.parquet"
    base = read_scores(args.main / old_ref, keys)["score"].to_numpy()
    np.testing.assert_array_equal(
        base, ranks(pair_keys.with_columns(pl.Series("score", old)))
    )
    combined = {"r02": base}
    for arm in ARMS:
        if test and arm != "behavioral":
            continue
        score = 2 * old
        for seed in (666, 42):
            prediction = read_scores(arm_folder(args.runs, arm, seed) / name, keys)
            score += ranks(prediction)
        combined[arm] = ranks(pair_keys.with_columns(pl.Series("score", score)))
    if test:
        submitted = read_scores(args.candidate, keys)["score"].to_numpy()
        np.testing.assert_array_equal(combined["behavioral"], submitted)
        return {
            "rows": len(keys),
            "feeds": expected[1],
            "candidate_sha256": hashlib.sha256(args.candidate.read_bytes()).hexdigest(),
        }
    results = {}
    for split, pick in (("tune", True), ("late", False)):
        select = keys["tuning"].to_numpy() == pick
        feeds = keys["feed_id"].to_numpy()[select]
        labels = keys["target"].to_numpy()[select]
        results[split] = {
            arm: ranking_metrics(feeds, labels, values[select])["ndcg"]
            for arm, values in combined.items()
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("main", "runs", "val", "template", "candidate", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    report = {"validation": verify_split(args, False), "test": verify_split(args, True)}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
