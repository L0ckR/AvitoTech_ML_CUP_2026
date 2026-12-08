"""Stage candidate features identically for uniformly reordered native choices and official slates."""

import ctypes
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl

from ..choice_expert.data import WORK as CHOICE
from ..choice_scale.data import WORK as SCALE
from ..market.graph import RAW_TRAIN, RAW_VAL, ROSTER, embeddings

WORK = Path("/tmp/avito-all-shards-boost")
HERE = Path(__file__).resolve().parent
PARTS = {
    "old": CHOICE / "train.npz",
    "added": SCALE / "added.npz",
    "val": CHOICE / "val.npz",
    "test": CHOICE / "test.npz",
}
WIDTH = 60


def make_projection():
    with np.load(PARTS["old"]) as z:
        ix = z["cand_idx"][::83].ravel()
    ix = ix[ix >= 0]
    v = embeddings(RAW_TRAIN)[ix].astype("f4")
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1)
    _, eigenvectors = np.linalg.eigh(v.T @ v)
    projection = np.rint(64 * eigenvectors[:, -10:].T).clip(-127, 127).astype("i1")
    np.save(WORK / "projection.npy", projection)


def pos_bins(position, end):
    # Position and distance from end enter the training margin only.
    p = np.digitize(position, [1, 2, 3, 5, 8, 12, 18, 28, 42, 65, 100, 150, 220])
    t = np.digitize(end - position, [1, 2, 3, 5, 8, 13, 21, 34, 55, 90, 150])
    n = np.digitize(end, [8, 20, 50, 90, 140, 220])
    return ((n * 14 + p) * 12 + t).astype("u2")


def table():
    control_files = sorted(json.loads(ROSTER.read_text()).values())[::2]
    assert len(control_files) == 64
    ids = (
        pl.scan_parquet(control_files).select("feed_id").collect()["feed_id"].to_numpy()
    )
    return np.sort(ids)


def stage(split):
    control = table() if split == "old" else None
    source = split in ("old", "added")
    root = (
        RAW_TRAIN
        if source
        else RAW_VAL
        if split == "val"
        else Path("/tmp/avito-ml-cup-2026/neural-raw/test")
    )
    emb = embeddings(root)
    projection = np.ascontiguousarray(np.load(WORK / "projection.npy"))
    dll = ctypes.CDLL(str(WORK / "features.so"))
    assert dll.feature_width() == WIDTH
    dll.describe.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 12 + [ctypes.c_int]
    dll.describe.restype = None
    rng = np.random.default_rng(712612)
    with np.load(PARTS[split]) as z:
        d = {k: z[k] for k in z.files if k not in ("uid", "timestamp")}
    if source:
        n = d["mask"].sum(axis=1)
        meta = np.zeros(len(n), dtype="?")
        if control is not None:
            meta = np.isin(d["feed"], control)
    else:
        n = np.diff(d["offset"])
    offsets = np.r_[0, n.cumsum()].astype("i8")
    dest = WORK / split
    dest.mkdir(exist_ok=True)
    features = np.lib.format.open_memmap(
        dest / "x.npy", mode="w+", dtype="f4", shape=(int(n.sum()), WIDTH)
    )
    if source:
        y = np.lib.format.open_memmap(
            dest / "y.npy", mode="w+", dtype="u1", shape=(len(features),)
        )
        pbin = np.lib.format.open_memmap(
            dest / "pos-cell.npy", mode="w+", dtype="u2", shape=(len(features),)
        )
        np.save(dest / "control.npy", meta)
    for start in range(0, len(n), 8192):
        stop = min(start + 8192, len(n))
        sl = slice(start, stop)
        a, b = offsets[start], offsets[stop]
        ss = slice(a, b)
        off = np.ascontiguousarray(offsets[start : stop + 1] - a)
        if source:
            mask = d["mask"][sl]
            order = np.argsort(rng.random(mask.shape, dtype="f4") + 2 * (~mask), axis=1)
            valid = np.arange(8)[None, :] < n[sl, None]
            row, col = np.nonzero(valid)
            j = order[row, col]
            g = start + row
            assert mask[row, j].all()
            ix, ct, raw = (
                np.ascontiguousarray(d[k][g, j]) for k in ("cand_idx", "cat", "raw")
            )
            pos = d["slot"][g, j]
            end = d["maxpos"][g]
            pbin[ss] = pos_bins(pos, end)
            y[ss] = d["target"][g, j]
        else:
            ix, ct, raw = (
                np.ascontiguousarray(d[k][ss]) for k in ("cand_idx", "cat", "raw")
            )
        assert ix.max() < len(emb) and d["hist_idx"][sl].max() < len(emb)
        raw = raw.astype("f4")
        inputs = [
            off,
            emb,
            ix,
            ct,
            raw,
            np.ascontiguousarray(d["user"][sl]),
            *(
                np.ascontiguousarray(d[k][sl])
                for k in ("hist_idx", "hcat", "htype", "hsource")
            ),
            projection,
            features[ss],
        ]
        dll.describe(stop - start, *[v.ctypes.data for v in inputs], 4)
        if not np.isfinite(features[ss]).all():
            raise ValueError("nonfinite feature")
    np.save(dest / "offsets.npy", offsets)
    np.save(dest / "feed.npy", d["feed"])
    if source:
        np.testing.assert_array_equal(
            np.add.reduceat(y.astype("i4"), offsets[:-1]), np.ones(len(n), "i4")
        )
        sel = np.repeat(meta, n)
        print(split, len(n), len(features), int(meta.sum()), int(sel.sum()), flush=True)
    else:
        np.save(dest / "item.npy", d["item"])
        print(split, len(n), len(features), flush=True)
    (dest / "done").write_text(str(len(features)))


def main():
    WORK.mkdir(exist_ok=True)
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-fopenmp",
            "-mavx2",
            "-fPIC",
            "-shared",
            str(HERE / "features.cpp"),
            "-o",
            str(WORK / "features.so"),
        ],
        check=True,
    )
    make_projection()
    for s in sys.argv[1:] or ("old", "val", "added"):
        stage(s)


if __name__ == "__main__":
    main()
