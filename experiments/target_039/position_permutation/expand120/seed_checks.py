"""Recount raw positives and compare each refit to its own archived seed on whole long feeds."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.position_permutation.refit import evaluate as old
from .roster_stage import WORK

HERE = Path(__file__).resolve().parent
OLD_OUT = old.HERE / "outputs"


def positive_check():
    matching = json.loads((HERE / "matching.json").read_text())
    pairs = pl.read_parquet(HERE / "pairs.parquet")
    old_pairs = pl.read_parquet(old.HERE / "pairs.parquet", columns=["selected_feed_id"])
    additions = pairs.join(old_pairs, on="selected_feed_id", how="anti")
    paths = json.loads((WORK / "raw-inventory.json").read_text())
    used = set(additions["selected_shard"]) | set(additions["control_shard"])
    source = pl.concat(
        [
            pl.scan_parquet(p).select(
                "feed_id",
                pl.col("target")
                .list.eval((pl.element() == 1).cast(pl.Int32))
                .list.sum()
                .alias("raw_positives"),
            )
            for name, p in paths.items()
            if int(name.split("-")[1]) in used
        ]
    ).collect()
    result = {}
    for arm in ("selected", "control"):
        joined = additions.select(pl.col(f"{arm}_feed_id").alias("feed_id"), f"{arm}_positives").join(
            source, on="feed_id", how="left", validate="1:1"
        )
        raw = joined["raw_positives"]
        assert not raw.has_nulls() and (raw == joined[f"{arm}_positives"]).all()
        actual = int(raw.sum())
        assert actual == matching["additional"][f"{arm}_positives"]
        result[arm] = actual
    return {"additional_pairs": len(additions), "new_shards": len(used), "raw_positives": result}


def main():
    baseline = pl.read_parquet(old.R02 / "ensemble-validation.parquet").sort(old.KEYS)
    for d in (OLD_OUT, HERE / "ranks"):
        keys = pl.read_parquet(d / "keys.parquet").cast({c: baseline.schema[c] for c in old.KEYS})
        assert keys.equals(baseline.select(old.KEYS))
    feed, wave = (baseline[c].to_numpy() for c in ("feed_id", "tuning"))
    starts = np.r_[0, np.flatnonzero(np.diff(feed)) + 1]
    groups = np.diff(np.r_[starts, len(feed)])
    group_lengths = np.repeat(groups, groups)
    labels = baseline["target"].to_numpy()
    discounts = 1 / np.log2(np.arange(group_lengths.max()) + 2)
    ideal = np.r_[0, discounts.cumsum()][np.add.reduceat(labels.astype(np.int64), starts)]
    assert (ideal > 0).all()
    saved = {}
    for seed in (42, 666, 2026):
        result = {}
        for name, folder, arm in (
            ("incumbent", OLD_OUT, "selected"),
            ("selected", HERE / "ranks", "selected"),
            ("matched", HERE / "ranks", "matched"),
        ):
            path = folder / f"{arm}-{seed}.npz"
            receipt = json.loads((folder / f"training-{seed}-{arm}.json").read_text())
            assert digest(path) == receipt["rank_sha256"]
            with np.load(path, allow_pickle=False) as pack:
                ranks = pack["rank"].astype(np.int32)
            assert ranks.shape == feed.shape
            assert np.array_equal(
                ranks[np.lexsort((ranks, feed))], np.arange(len(ranks)) - np.repeat(starts, groups) + 1
            )
            result[name] = np.add.reduceat(discounts[group_lengths - ranks] * labels, starts) / ideal
        by_wave = {}
        for label, flag, expected in (("early", True, 639), ("late", False, 1487)):
            idx = (groups >= 120) & (wave[starts] == flag)
            assert idx.sum() == expected
            means = {k: float(v[idx].mean()) for k, v in result.items()}
            by_wave[label] = {
                "ndcg": means,
                "selected_minus_incumbent": means["selected"] - means["incumbent"],
                "selected_minus_matched": means["selected"] - means["matched"],
            }
        saved[str(seed)] = by_wave
    report = {
        "raw_check": positive_check(),
        "long_by_seed": saved,
        "metric": "Per-feed DCG from unique archived ordinal rank and raw validation label. Mean over long feeds only.",
    }
    (HERE / "seed_checks.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--positives-only", action="store_true")
    if cli.parse_args().positives_only:
        print(positive_check())
    else:
        main()
