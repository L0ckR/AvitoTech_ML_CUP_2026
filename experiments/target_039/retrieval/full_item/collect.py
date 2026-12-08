"""Aggregate every production shard into label-conditioned priors for evaluation items."""

import argparse
import json
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
RAW = Path("/tmp/avito-ml-cup-2026/neural-raw")
VAL = Path("/tmp/avito-model-plan/real_val")
LOCAL_OUT = Path("/tmp/avito-fulltrain/full-item-039")
NUMERIC = tuple(f"f{i}" for i in range(1, 6))
FIELDS = ("item_id", "category_id", "pos", "target", *NUMERIC)
RECENT_START = int(datetime(2026, 9, 16, tzinfo=timezone.utc).timestamp())
ABSOLUTE_SIZE = 8192
ABSOLUTE_EDGES = (1, 2, 5, 9, 17, 33, 65, 129, 257)
SIZE_EDGES = (12, 25, 50, 100, 200)
FEATURE_CELLS = 3 ** len(NUMERIC)
CONTEXT_GROUPS = 64 * (len(ABSOLUTE_EDGES) + 1) * 5 * (len(SIZE_EDGES) + 1)


def shard_number(path):
    return int(Path(path).name.split("-")[1])


def load_file(path, archive):
    source = path if archive is None else BytesIO(archive.read(path))
    return pl.read_parquet(source, columns=("timestamp", *FIELDS))


def raw_candidates(root):
    return pl.scan_parquet(sorted((root / "impressions").glob("*.parquet"))).select(
        "timestamp", "item_id"
    )


def collect_eval_ids(val, test):
    frame = pl.concat([raw_candidates(val), raw_candidates(test)]).collect()
    items = frame["item_id"].explode().drop_nulls()
    ids = items.filter(items > 0).unique().sort().to_numpy().astype(np.int32)
    print(
        f"Candidate item index contains {len(ids):,} distinct positive keys", flush=True
    )
    return ids, frame["timestamp"].min()


def flatten(feeds):
    if feeds["pos"].list.len().min() <= 0:
        raise ValueError("Empty production feed")
    return feeds.with_columns(
        pl.col("pos").list.max().alias("last_pos"),
        pl.col("pos").list.len().alias("length"),
    ).explode(FIELDS)


def cell_indices(frame, cuts):
    cat = frame["category_id"].to_numpy().astype(np.int32)
    pos = frame["pos"].to_numpy().astype(np.int32)
    tail = np.minimum(frame["last_pos"].to_numpy().astype(np.int32) - pos, 4)
    n = frame["length"].to_numpy().astype(np.int32)
    y = frame["target"].to_numpy().astype(np.int32)
    if not (
        (pos >= 0).all()
        and (tail >= 0).all()
        and ((cat >= 0) & (cat < 64)).all()
        and ((y == 0) | (y == 1)).all()
    ):
        raise ValueError("Invalid production position, category or target")
    position_group = np.searchsorted(ABSOLUTE_EDGES, pos, side="right")
    size_group = np.searchsorted(SIZE_EDGES, n, side="right")
    group = (cat * (len(ABSOLUTE_EDGES) + 1) + position_group) * 5 + tail
    group = group * (len(SIZE_EDGES) + 1) + size_group
    code = np.zeros(len(pos), dtype=np.int32)
    for col, boundaries in zip(NUMERIC, cuts):
        v = frame[col].fill_nan(0).fill_null(0).to_numpy()
        code = code * 3 + np.searchsorted(boundaries, v, side="right")
    return np.minimum(pos, ABSOLUTE_SIZE - 1), group, group * FEATURE_CELLS + code, y


def build_expected(paths, archive, seed):
    """Learn smoothing tables in each half; a shard later uses the other half."""
    if {shard_number(path) % 2 for path in paths} != {0, 1}:
        raise ValueError("Expected both parity folds when building exposure estimates")
    rng = np.random.default_rng(seed)
    sampled = []
    for path in paths:
        frame = flatten(load_file(path, archive))
        take = rng.choice(len(frame), min(32768, len(frame)), replace=False)
        sampled.append(
            frame[take].select(pl.col(NUMERIC).fill_nan(0).fill_null(0)).to_numpy()
        )
    cuts = np.quantile(np.concatenate(sampled), [1 / 3, 2 / 3], axis=0).T
    pos_views, pos_clicks = (np.zeros((2, ABSOLUTE_SIZE), np.int32) for _ in range(2))
    joint_views, joint_clicks = (
        np.zeros((2, CONTEXT_GROUPS * FEATURE_CELLS), np.int32) for _ in range(2)
    )
    for path in paths:
        rows = flatten(load_file(path, archive))
        fold = shard_number(path) % 2
        pos, _, code, y = cell_indices(rows, cuts)
        np.add.at(pos_views[fold], pos, 1)
        np.add.at(pos_clicks[fold], pos, y)
        np.add.at(joint_views[fold], code, 1)
        np.add.at(joint_clicks[fold], code, y)
    rates = pos_clicks.sum(1, keepdims=True) / pos_views.sum(1, keepdims=True)
    absolute = (pos_clicks + 20 * rates) / (pos_views + 20)
    coarse_views = joint_views.reshape(2, CONTEXT_GROUPS, FEATURE_CELLS).sum(2)
    coarse_clicks = joint_clicks.reshape(2, CONTEXT_GROUPS, FEATURE_CELLS).sum(2)
    coarse = (coarse_clicks + 50 * rates) / (coarse_views + 50)
    # Reshape to avoid materializing a repeated matrix of coarse priors.
    fine = (
        (
            joint_clicks.reshape(2, CONTEXT_GROUPS, FEATURE_CELLS)
            + 150 * coarse[..., None]
        )
        / (joint_views.reshape(2, CONTEXT_GROUPS, FEATURE_CELLS) + 150)
    ).reshape(2, -1)
    details = {
        "source_parts": [Path(x).name for x in paths],
        "source_candidate_rows": pos_views.sum(1).tolist(),
        "feature_terciles": cuts.tolist(),
        "absolute_seen_cells": (pos_views > 0).sum(1).tolist(),
        "joint_seen_cells": (joint_views > 0).sum(1).tolist(),
    }
    return cuts, absolute.astype(np.float32), fine.astype(np.float32), details


def accumulate(paths, archive, item_ids, first_eval, cuts, absolute, context):
    """Map one shard at a time to compact per-item counts and expected sums."""
    lookup = np.full(int(item_ids.max()) + 1, -1, dtype=np.int32)
    lookup[item_ids] = np.arange(len(item_ids), dtype=np.int32)
    fields = (
        "views",
        "clicks",
        "recent_views",
        "recent_clicks",
        "first_seen",
        "last_seen",
    )
    counts = {name: np.zeros(len(item_ids), dtype=np.int32) for name in fields}
    counts["first_seen"].fill(np.iinfo(np.int32).max)
    expected = {
        name: np.zeros(len(item_ids), dtype=np.float64)
        for name in ("expected_absolute", "expected_context", "recent_expected_context")
    }
    scanned = retained = all_rows = recent_rows = 0
    for i, path in enumerate(paths, 1):
        feeds = load_file(path, archive)
        if feeds["timestamp"].max() >= first_eval:
            raise ValueError("Training observations must strictly precede evaluation")
        scanned += len(feeds)
        rows = flatten(feeds)
        all_rows += len(rows)
        recent_rows += rows.select((pl.col("timestamp") >= RECENT_START).sum()).item()
        items = rows["item_id"].to_numpy()
        available = (items > 0) & (items < len(lookup))
        target = np.full(len(items), -1, dtype=np.int32)
        target[available] = lookup[items[available]]
        keep = target >= 0
        target = target[keep]
        rows = rows.filter(pl.Series(keep))
        if len(rows):
            pos, _, cell, y = cell_indices(rows, cuts)
            timestamps = rows["timestamp"].to_numpy()
            recent = timestamps >= RECENT_START
            fold = 1 - shard_number(path) % 2
            np.add.at(counts["views"], target, 1)
            np.add.at(counts["clicks"], target, y)
            np.add.at(counts["recent_views"], target[recent], 1)
            np.add.at(counts["recent_clicks"], target[recent], y[recent])
            np.minimum.at(counts["first_seen"], target, timestamps)
            np.maximum.at(counts["last_seen"], target, timestamps)
            np.add.at(expected["expected_absolute"], target, absolute[fold, pos])
            np.add.at(expected["expected_context"], target, context[fold, cell])
            np.add.at(
                expected["recent_expected_context"],
                target[recent],
                context[fold, cell[recent]],
            )
        retained += len(rows)
        if i % 32 == 0 or i == len(paths):
            print(
                f"Aggregated {i}/{len(paths)} shards, {retained:,} matched candidate impressions",
                flush=True,
            )
    used = counts["views"] > 0
    total = {
        "parts": len(paths),
        "production_feeds": scanned,
        "production_candidate_rows": all_rows,
        "recent_candidate_rows": recent_rows,
        "matched_observations": retained,
        "matched_distinct_items": int(used.sum()),
        "evaluation_item_ids": len(item_ids),
        "recent_start": RECENT_START,
        "latest_observation": int(counts["last_seen"].max()),
    }
    if counts["views"].sum() != retained or np.any(
        counts["recent_views"] > counts["views"]
    ):
        raise AssertionError("Exposure counts did not balance")
    result = pl.DataFrame(
        {
            "item_id": item_ids[used],
            **{name: values[used] for name, values in {**counts, **expected}.items()},
        }
    )
    return result, total


def run(args, paths, archive):
    ids, cutoff = collect_eval_ids(args.val, args.test)
    propensity_paths = (
        [path for path in paths if shard_number(path) % 64 in (11, 12)]
        if archive is not None
        else paths
    )
    cuts, pos, context, details = build_expected(propensity_paths, archive, 492)
    features, report = accumulate(paths, archive, ids, cutoff, cuts, pos, context)
    if archive is not None and (report["parts"], report["production_feeds"]) != (
        512,
        3151208,
    ):
        raise ValueError("Unexpected coverage of the production archive")
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as temp:
        stage = Path(temp)
        features.write_parquet(stage / "item-aggregates.parquet", compression="zstd")
        (stage / "item-aggregates.json").write_text(
            json.dumps(
                {"coverage": report, "expected": details}, indent=2, allow_nan=False
            )
            + "\n"
        )
        for path in stage.iterdir():
            path.replace(args.out / path.name)
    print(json.dumps(report), flush=True)


def paths_in(archive):
    return sorted(
        name
        for name in archive.namelist()
        if "/train/impressions/" in name and name.endswith(".parquet")
    )


if __name__ == "__main__":
    kaggle = Path("/kaggle/input")
    if kaggle.is_dir():
        (archive_default,) = kaggle.rglob("competition.zip")
        (prepared,) = kaggle.rglob("prior-map.json")
        val, test = prepared.parent / "val", prepared.parent / "test"
        out = Path("/kaggle/working")
    else:
        archive_default, val, test, out = (
            RAW.parent / "competition-index.zip",
            VAL,
            RAW / "test",
            LOCAL_OUT,
        )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=archive_default)
    parser.add_argument("--raw-train", type=Path)
    parser.add_argument("--val", type=Path, default=val)
    parser.add_argument("--test", type=Path, default=test)
    parser.add_argument("--out", type=Path, default=out)
    args = parser.parse_args()
    if args.raw_train is not None:
        run(args, sorted((args.raw_train / "impressions").glob("*.parquet")), None)
    else:
        with ZipFile(args.archive) as archive:
            run(args, paths_in(archive), archive)
