"""Fit a CPU CatBoost query model with a fixed training-only empirical position offset."""

import argparse
import gc
import json
import time

import numpy as np
from catboost import CatBoostRanker, Pool

from .stage import HERE, WORK, WIDTH

TREES = 128


def data(arm):
    pieces = []
    cells = []
    labels = []
    group_sizes = []
    for split in ["old"] if arm == "control64" else ["old", "added"]:
        dest = WORK / split
        if not (dest / "done").exists():
            raise RuntimeError("Unfinished feature stage: " + split)
        sizes = np.diff(np.load(dest / "offsets.npy"))
        keep = (
            np.load(dest / "control.npy")
            if arm == "control64"
            else np.ones(len(sizes), "?")
        )
        take = np.flatnonzero(np.repeat(keep, sizes)) if arm == "control64" else None
        pieces.append((dest, take))
        group_sizes.append(sizes[keep])

        def load(name):
            a = np.load(dest / (name + ".npy"), mmap_mode="r")
            return a if take is None else a[take]

        cells.append(load("pos-cell"))
        labels.append(load("y"))
    sz = np.concatenate(group_sizes)
    cell = np.concatenate(cells)
    y = np.concatenate(labels)
    # Re-estimate the offset using the same source arms as the learned splits.
    freq = np.bincount(cell, minlength=1200)
    pos = np.bincount(cell, weights=y, minlength=len(freq))
    prior = (pos + 80 * y.mean()) / (freq + 80)
    logit = (np.log(prior) - np.log1p(-prior)).astype("f4")
    x = np.empty((len(y), WIDTH), dtype="f4", order="F")
    start = 0
    for path, take in pieces:
        rows = np.load(path / "x.npy", mmap_mode="r")
        length = len(rows) if take is None else len(take)
        for a in range(0, length, 131072):
            b = min(length, a + 131072)
            x[start + a : start + b] = rows[a:b] if take is None else rows[take[a:b]]
        start += length
    assert start == len(x) and np.all(
        np.add.reduceat(y.astype("i4"), np.r_[0, sz.cumsum()[:-1]]) == 1
    )
    groups = np.repeat(np.arange(len(sz), dtype="i4"), sz)
    counts = dict(
        feeds=len(sz),
        rows=len(y),
        positive=int(y.sum()),
        shards=64 if arm == "control64" else 512,
    )
    print(arm, counts, "constructing pool", flush=True)
    pool = Pool(x, y, group_id=groups, baseline=logit[cell], thread_count=4)
    return pool, counts


def train(arm):
    tic = time.perf_counter()
    pool, counts = data(arm)
    gc.collect()
    directory = WORK / arm
    directory.mkdir(exist_ok=True)
    params = dict(
        iterations=TREES,
        depth=6,
        learning_rate=0.15,
        loss_function="QuerySoftMax",
        l2_leaf_reg=12.0,
        border_count=32,
        random_seed=666,
        task_type="CPU",
        thread_count=4,
        bootstrap_type="Bernoulli",
        subsample=0.6,
        sampling_unit="Group",
        random_strength=0.6,
        rsm=0.85,
        train_dir=str(directory / "fit"),
        metric_period=32,
        verbose=32,
        allow_writing_files=True,
    )
    print(arm, "fitting", flush=True)
    model = CatBoostRanker(**params)
    model.fit(pool)
    model.save_model(str(directory / "ranker.cbm"))
    assert model.tree_count_ == TREES
    counts.update(
        cpu_threads=4, trees=TREES, seconds=time.perf_counter() - tic, config=params
    )
    (HERE / (arm + "-fit.json")).write_text(json.dumps(counts, indent=2) + "\n")
    print(arm, counts["seconds"], "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=["control64", "all512"])
    train(parser.parse_args().arm)
