"""Read complete production slates, their canonical r02 features, and out-of-shard priors."""

import hashlib
import json
from pathlib import Path
import sys

sys.path.append("/tmp/avito-gate-temporal-venv/lib/python3.12/site-packages")
import numpy as np
import polars as pl
import torch as torch
from experiments.target_039.position_permutation.refit import train as canonical
from neural_prepare import PRIOR_SOURCE_INDICES
from item_priors import priors_from_impressions
from ..shared_assortment.stage import FILES
from ..exact_covisits.release.features import VAL, TEST

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-order-selected-r02")
ROSTER = Path("/tmp/avito-order-mixture/rosters.parquet")
if not ROSTER.is_file():
    ROSTER = HERE.parent / "order_mixture" / "rosters.parquet"
ARMS = ["new", "old", "random"]
OLD_INVENTORY = json.loads(canonical.INVENTORY.read_text())
SOURCE = {int(Path(p).name.split("-")[1]): Path(p) for p in FILES}
SAMPLE = {int(name.split("-")[1]) for name in OLD_INVENTORY}
REQUIRED = [
    "feed_id",
    "arm",
    "pair_id",
    "size",
    "positives",
    "timestamp",
    "user_id",
    "shard",
]


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, value):
    tmp = Path(path).with_suffix(".partial")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def priors():
    WORK.mkdir(parents=True, exist_ok=True)
    assert digest(canonical.PRIOR) == canonical.PRIOR_SUM
    for shard in sorted(SAMPLE.intersection(PRIOR_SOURCE_INDICES)):
        path = WORK / f"prior-excluding-{shard}.parquet"
        if path.exists():
            continue
        rest = [SOURCE[s] for s in PRIOR_SOURCE_INDICES if s != shard]
        p = priors_from_impressions(pl.scan_parquet(rest))
        tmp = path.with_suffix(".partial")
        p.write_parquet(tmp, compression="zstd")
        tmp.replace(path)
        print("prior excluding", shard, len(p), flush=True)


def roster():
    table = pl.read_parquet(ROSTER)
    validate = set(REQUIRED).issubset(table.columns)
    assert validate, (ROSTER, table.schema)
    table = table.select(REQUIRED).sort("pair_id", "arm")
    assert not table.null_count().to_numpy().sum()
    assert set(table["arm"]) == set(ARMS) and table["feed_id"].n_unique() == len(table)
    n = table["pair_id"].n_unique()
    assert (
        all(table.filter(pl.col("arm") == a)["pair_id"].n_unique() == n for a in ARMS)
        and len(table) == 3 * n
    )
    val, test = [
        pl.scan_parquet(str(root / "*.parquet"))
        .select("feed_id", "user_id", "timestamp")
        .collect()
        for root in [VAL, TEST]
    ]
    assert not np.intersect1d(
        table["feed_id"].to_numpy(),
        np.r_[val["feed_id"].to_numpy(), test["feed_id"].to_numpy()],
    ).size
    known = table.filter(pl.col("user_id") > 0)["user_id"].to_numpy()
    report = dict(
        roster_sha256=digest(ROSTER),
        groups=n,
        shards=table["shard"].n_unique(),
        max_timestamp=table["timestamp"].max(),
        min_evaluation_time=val["timestamp"].min(),
        known_holdout_user_overlaps=len(
            np.intersect1d(known, val["user_id"].to_numpy())
        ),
        known_test_user_overlaps=len(np.intersect1d(known, test["user_id"].to_numpy())),
        arms={},
    )
    assert (
        table["timestamp"].max() < val["timestamp"].min()
        and report["known_holdout_user_overlaps"] == 0
    )
    for a in ARMS:
        d = table.filter(pl.col("arm") == a)
        ns = d["size"].to_numpy()
        report["arms"][a] = dict(
            feeds=len(d),
            rows=int(ns.sum()),
            positives=int(d["positives"].sum()),
            short=int((ns <= 50).sum()),
            medium=int(((ns > 50) & (ns < 120)).sum()),
            long=int((ns >= 120).sum()),
            size_mean=float(ns.mean()),
            known_buyers=d.filter(pl.col("user_id") > 0)["user_id"].n_unique(),
        )
    return table, report


def prepare(state):
    priors()
    r, report = roster()
    assert set(r["shard"]).issubset(SAMPLE)
    root = WORK / report["roster_sha256"][:14]
    root.mkdir(parents=True, exist_ok=True)
    stages = {}
    numbers = sorted(r["shard"].unique())
    inputs = [k for k in state["feature_names"] if not k.startswith("item_")]
    wanted = ["feed_id", "item_id", "pos", *inputs]
    for j, num in enumerate(numbers):
        rawroot = SOURCE[num]
        ids = r.filter(pl.col("shard") == num)["feed_id"].implode()
        path = root / f"{num:03}-raw.parquet"
        features = root / f"{num:03}-numeric.parquet"
        if not (path.exists() and features.exists()):
            raw = (
                pl.scan_parquet(rawroot).filter(pl.col("feed_id").is_in(ids)).collect()
            )
            subset = (
                r.filter(pl.col("shard") == num)
                .select("feed_id", "user_id", "timestamp", "size", "positives")
                .sort("feed_id")
            )
            true = raw.select(
                "feed_id",
                "user_id",
                "timestamp",
                pl.col("item_id").list.len().alias("size"),
                pl.col("target")
                .list.eval(pl.element().cast(pl.Int32))
                .list.sum()
                .alias("positives"),
            ).sort("feed_id")
            assert true.cast(subset.schema).equals(subset)
            feat = (
                pl.scan_parquet(canonical.FEATURES / "train" / rawroot.name)
                .filter(pl.col("feed_id").is_in(ids))
                .select(wanted)
                .collect()
            )
            if len(feat) != subset["size"].sum():
                raise RuntimeError(f"Wrong feature length on {num}")
            raw.write_parquet(path, compression="lz4")
            feat.write_parquet(features, compression="lz4")
        # Partition before applying the causal item prior; normal prepared features are identical across groups.
        group = num if num in PRIOR_SOURCE_INDICES else 1000 + num % 6
        stages.setdefault(group, []).append((path, features))
    datasets = []
    lookup = {}
    for key, items in sorted(stages.items()):
        numer = pl.read_parquet([p[1] for p in items])
        ref = WORK / f"prior-excluding-{key}.parquet" if key < 1000 else canonical.PRIOR
        unique = numer["item_id"].unique().implode()
        pri = pl.scan_parquet(ref).filter(pl.col("item_id").is_in(unique)).collect()
        d = canonical.FeedData(
            canonical.RAW,
            history_limit=256,
            features=numer,
            feature_names=state["feature_names"],
            prior_table=pri,
            files=[p[0] for p in items],
        )
        d.set_normalization(state["normalization"])
        ind = len(datasets)
        for j, feed in enumerate(d.feeds["feed_id"].to_numpy()):
            lookup[int(feed)] = (ind, j)
        datasets.append(d)
        print(
            "loaded block", key, "feeds", len(d), "candidates", len(d.keys), flush=True
        )
    assert len(lookup) == len(r)
    planar = {a: r.filter(pl.col("arm") == a).sort("pair_id") for a in ARMS}
    loc = {
        a: np.array([lookup[k] for k in table["feed_id"]], "i4")
        for a, table in planar.items()
    }
    report["prior_exclusions"] = sorted(set(numbers).intersection(PRIOR_SOURCE_INDICES))
    report["default_prior_sha256"] = digest(canonical.PRIOR)
    report["complete_rows"] = sum(len(d.keys) for d in datasets)
    write(HERE / "inputs.json", report)
    return datasets, loc, planar


if __name__ == "__main__":
    priors()
