"""Fit a single native GPU CatBoost QuerySoftMax model from the complete source Pool."""

import argparse
import os
import json
import subprocess
import time
import numpy as np
from catboost import CatBoostRanker, Pool
from .stage import HERE, WORK
from .train import data, TREES


def settings(smoke=False):
    return dict(
        iterations=3 if smoke else TREES,
        depth=6,
        learning_rate=0.15,
        loss_function="QuerySoftMax",
        l2_leaf_reg=12.0,
        border_count=32,
        random_seed=666,
        task_type="GPU",
        devices="0",
        thread_count=2,
        boosting_type="Plain",
        bootstrap_type="Bernoulli",
        subsample=0.6,
        random_strength=0.6,
        gpu_ram_part=0.10 if smoke else 0.78,
        data_partition="DocParallel",
        allow_writing_files=not smoke,
        metric_period=16,
        verbose=False if smoke else 16,
    )


def memory():
    r = subprocess.run(
        [
            "/usr/lib/wsl/lib/nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,memory.free",
            "--format=csv,noheader",
        ],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    return r.stdout.strip()


def prequantize(arm):
    os.sched_setaffinity(
        0, sorted(os.sched_getaffinity(0))[: (4 if arm == "all512" else 2)]
    )
    pool, meta = data(arm)
    # CatBoost exposes quantization separately from fit and reads thread-count from the pool constructor.
    pool.quantize(border_count=32, random_seed=666, task_type="GPU")
    dest = WORK / ("gpu-" + arm)
    dest.mkdir(exist_ok=True)
    pool.save(str(dest / "quantized.pool"))
    (dest / "source.json").write_text(json.dumps(meta) + "\n")
    print("quantized", meta, (dest / "quantized.pool").stat().st_size, flush=True)


def restore_offsets(pool, arm):
    cells = []
    labels = []
    sizes = []
    for name in ["old"] if arm == "control64" else ["old", "added"]:
        src = WORK / name
        n = np.diff(np.load(src / "offsets.npy"))
        c = np.load(src / "pos-cell.npy", mmap_mode="r")
        y = np.load(src / "y.npy", mmap_mode="r")
        if arm == "control64":
            feeds = np.load(src / "control.npy")
            keep = np.repeat(feeds, n)
            c, y, n = c[keep], y[keep], n[feeds]
        cells.append(c)
        labels.append(y)
        sizes.append(n)
    cell = np.concatenate(cells)
    labels = np.concatenate(labels)
    n = np.concatenate(sizes)
    ct = np.bincount(cell, minlength=1200)
    pos = np.bincount(cell, weights=labels, minlength=len(ct))
    p = (pos + 80 * labels.mean()) / (ct + 80)
    logit = (np.log(p) - np.log1p(-p)).astype("f4")[cell]
    pool.set_baseline(logit)
    np.testing.assert_array_equal(pool.get_baseline()[:, 0], logit)
    gids = pool.get_group_id_hash()
    np.testing.assert_array_equal(
        np.r_[0, 1 + np.flatnonzero(gids[:-1] != gids[1:]), len(gids)],
        np.r_[0, n.cumsum()],
    )
    # Probe entire disjoint groups to verify target order without string expansion of the whole pool.
    assert np.all(np.add.reduceat(labels.astype("i4"), np.r_[0, n.cumsum()[:-1]]) == 1)
    off = np.r_[0, n.cumsum()]
    q = np.sort(np.random.default_rng(666).choice(len(n), 128, replace=False))
    ix = np.concatenate([np.arange(off[j], off[j + 1]) for j in q])
    actual = np.asarray(pool.slice(ix).get_label()).astype("f4")
    np.testing.assert_array_equal(actual, labels[ix])
    return dict(
        offset_min=float(logit.min()), offset_max=float(logit.max()), groups=len(n)
    )


def train(arm):
    dest = WORK / ("gpu-" + arm)
    start = time.perf_counter()
    pool = Pool("quantized://" + str(dest / "quantized.pool"), thread_count=2)
    meta = json.loads((dest / "source.json").read_text())
    assert pool.num_row() == meta["rows"] and pool.num_col() == 60
    meta["verified_offsets"] = restore_offsets(pool, arm)
    params = settings()
    params["train_dir"] = str(dest / "fit")
    state = memory()
    print(state, "fitting", meta, flush=True)
    model = CatBoostRanker(**params).fit(pool)
    model.save_model(str(dest / "ranker.cbm"))
    meta.update(
        start_gpu=state,
        finish_gpu=memory(),
        seconds=time.perf_counter() - start,
        settings=params,
    )
    (HERE / ("gpu-" + arm + "-fit.json")).write_text(json.dumps(meta, indent=2) + "\n")
    print(meta, flush=True)


def tiny():
    x = np.random.default_rng(6651).random((3200, 60), dtype="f4")
    p = Pool(
        x,
        np.tile(np.arange(8) == 3, 400).astype("u1"),
        group_id=np.repeat(np.arange(400), 8),
        baseline=x[:, 0],
        thread_count=1,
    )
    tic = time.perf_counter()
    init = memory()
    model = CatBoostRanker(**settings(True)).fit(p)
    score = model.predict(x[:32])
    assert np.isfinite(score).all() and np.std(score) > 0
    record = dict(
        begin=init,
        end=memory(),
        seconds=time.perf_counter() - tic,
        rows=len(x),
        trees=model.tree_count_,
        std=float(np.std(score)),
    )
    print(record)
    (HERE / "gpu-smoke.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("command", choices=["tiny", "prepare", "train"])
    a.add_argument("arm", nargs="?", default="all512", choices=["all512", "control64"])
    p = a.parse_args()
    if p.command == "tiny":
        tiny()
    elif p.command == "prepare":
        prequantize(p.arm)
    else:
        train(p.arm)
