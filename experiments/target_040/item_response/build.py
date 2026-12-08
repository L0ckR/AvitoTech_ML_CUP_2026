"""Fit two display-context models on disjoint buyers and accumulate out-of-fold item residuals."""
import argparse
from dataclasses import dataclass
import fcntl
from pathlib import Path

import numpy as np
import polars as pl

from neural_prepare import write_json

RAW = Path(".cache/target040/raw/competition")
WORK = Path(".cache/target040/item-response")
POSITION = (1, 2, 4, 8, 16, 32, 64, 100, 150, 200, 250)
FROM_END = (1, 2, 4, 10, 40, 100)
SIZE = (20, 50, 120)
BASE_CELLS = (len(POSITION)+1) * (len(FROM_END)+1) * (len(SIZE)+1)
# Includes a dedicated missing bin and a separate bin for the pooled missing category.
DETAIL_CELLS = 6 * 4 * 4 * 129


def buckets(values, cuts):
    result = np.searchsorted(cuts, values, side="right").astype("i4")
    result[~np.isfinite(values)] = len(cuts)+1
    return result


@dataclass
class Rows:
    sizes: np.ndarray
    fold: np.ndarray
    item: np.ndarray
    y: np.ndarray
    base: np.ndarray
    full: np.ndarray


def load(path, excluded):
    frame = pl.read_parquet(path, columns=["feed_id","user_id","pos","target","category_id","item_id","f1","f3","f5"])
    users = frame["user_id"].to_numpy()
    frame = frame.filter(pl.Series(~np.isin(users, excluded)))
    users = frame["user_id"].to_numpy()
    feed = frame["feed_id"].to_numpy()
    sizes = frame["item_id"].list.len().to_numpy().astype("i4")
    starts = np.r_[np.int32(0), sizes.cumsum(dtype="i4")[:-1]]

    def flat(name):
        return frame[name].explode().to_numpy()

    pos = flat("pos").astype("i4")
    distance = np.repeat(np.maximum.reduceat(pos, starts), sizes) - pos
    pos_bin = np.searchsorted(POSITION, pos, side="right").astype("i4")
    end_bin = np.searchsorted(FROM_END, distance, side="right").astype("i4")
    size_bin = np.repeat(np.searchsorted(SIZE, sizes, side="right"), sizes).astype("i4")
    base = (pos_bin * (len(FROM_END)+1) + end_bin) * (len(SIZE)+1) + size_bin
    cat = flat("category_id").astype("i4")
    if cat.min() < -1 or cat.max() > 127:
        raise ValueError("Unexpected category range")
    extra = buckets(flat("f1"), (.15,.35,.65,.85))
    extra = extra * 4 + buckets(flat("f3"), (.2,.8))
    extra = extra * 4 + buckets(flat("f5"), (.2,.8))
    extra = extra * 129 + cat + 1
    fold = np.repeat(np.where(users > 0, users, feed) & 1, sizes).astype("i4")
    y = flat("target")
    if not np.isin(y, [0,1]).all() or (np.add.reduceat(y, starts, dtype="i4") < 1).any():
        raise ValueError("Expected nonempty positive lists in official train")
    return Rows(sizes, fold, flat("item_id"), y, base, base * DETAIL_CELLS + extra)


def paths(raw, split):
    files = sorted((raw / split / "impressions").glob("part-*.parquet"))
    if len(files) != (512 if split == "train" else 64):
        raise ValueError(f"Incomplete split {split}")
    return files


def fit_rates(files, excluded):
    num_cells = BASE_CELLS * DETAIL_CELLS
    exposure = np.zeros((2, num_cells), dtype="i4")
    clicks = np.zeros_like(exposure)
    rows = feeds = positives = 0
    for i, path in enumerate(files, 1):
        data = load(path, excluded)
        cell = data.fold * num_cells + data.full
        np.add.at(exposure.ravel(), cell, 1)
        np.add.at(clicks.ravel(), cell[data.y > 0], 1)
        rows += len(data.y)
        feeds += len(data.sizes)
        positives += int(data.y.sum())
        if i % 128 == 0:
            print("calibrated", i, "shards", flush=True)
    def reduce(arr):
        return arr.reshape(2, BASE_CELLS, DETAIL_CELLS).sum(2)
    nb, kb = reduce(exposure), reduce(clicks)
    base = (kb + .02*30) / (nb+30)
    full = (clicks + 50 * np.repeat(base, DETAIL_CELLS, axis=1)) / (exposure+50)
    return base, full, dict(train_feeds=feeds, train_rows=rows, positives=positives,
                            fold_rows=nb.sum(axis=1).tolist(), fold_hits=kb.sum(axis=1).tolist())


def expectations(rate, sizes, starts, clicks):
    weights = rate * np.repeat(clicks / np.add.reduceat(rate, starts), sizes)
    np.testing.assert_allclose(np.add.reduceat(weights, starts), clicks, rtol=1e-11)
    return weights


def build(raw, work):
    files = paths(raw, "train")
    queries = [pl.scan_parquet(paths(raw,s)) for s in ("val","test")]
    excluded = pl.concat([q.select("user_id").unique().collect() for q in queries]).unique()["user_id"].to_numpy()
    excluded = excluded[excluded > 0]
    items = pl.concat([q.select(pl.col("item_id").explode()).unique().collect() for q in queries]).unique()["item_id"].sort().to_numpy()
    if items[0] < 0:
        raise ValueError("Unexpected evaluation item ID")
    # Project an item table onto requested keys. The training folds and rates use every eligible train item.
    index = np.zeros(int(items[-1])+2, dtype="i4")
    index[items] = np.arange(1, len(items)+1, dtype="i4")
    base, full, receipt = fit_rates(files, excluded)
    shown = np.zeros(len(items)+1, dtype="i4")
    hits = np.zeros_like(shown)
    exp_pos, exp_context = [np.zeros(len(shown), dtype="f8") for _ in range(2)]
    for i, path in enumerate(files, 1):
        d = load(path, excluded)
        if d.item.min() < 0:
            raise ValueError("Unexpected train item ID")
        key = index[np.minimum(d.item, len(index)-1)]
        starts = np.r_[np.int32(0), d.sizes.cumsum(dtype="i4")[:-1]]
        count = np.add.reduceat(d.y, starts, dtype="i4")
        np.add.at(shown, key, 1)
        np.add.at(hits, key[d.y > 0], 1)
        for arr, rate in ((exp_pos, base[1-d.fold, d.base]), (exp_context, full[1-d.fold, d.full])):
            np.add.at(arr, key, expectations(rate, d.sizes, starts, count))
        if i % 128 == 0:
            print("accumulated", i, "shards", flush=True)
    if shown.sum() != receipt["train_rows"] or hits.sum() != receipt["positives"]:
        raise ValueError("Lost source occurrences")
    for arr in (exp_pos, exp_context):
        np.testing.assert_allclose(arr.sum(), hits.sum(), rtol=1e-9)
    table = pl.DataFrame(dict(item_id=items, shown=shown[1:], hits=hits[1:],
                              expected_position=exp_pos[1:], expected_context=exp_context[1:]))
    out = work / "items.parquet"
    tmp = out.with_suffix(".partial")
    table.write_parquet(tmp)
    tmp.replace(out)
    receipt.update(queried_items=len(items), covered_items=int((shown[1:]>0).sum()),
                   retained_train_rows=int(shown[1:].sum()), known_eval_users_excluded=len(excluded))
    write_json(work/"source.json", receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=RAW)
    p.add_argument("--work", type=Path, default=WORK)
    args = p.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    with (args.work/"build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build(args.raw, args.work)
