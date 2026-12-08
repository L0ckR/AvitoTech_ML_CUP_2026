"""Fit the two nested sizes with the identical exact co-visit matrix, exposure surface and LambdaMART recipe."""

import gc
import hashlib
import json
from pathlib import Path
import time
import lightgbm as lgb
import numpy as np
from avito_ranker.data.flatten import rows_of_feeds
from ..dec04_bounded_features.covis import NAMES
from ..dec04_exposure import fit
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_global_panel.panel import ARMS, OUT as TREE, STORE
from ..dec05_global_panel.train import CONFIG, ROUNDS
from ..fdx_pilot.train import write_array
from .panel import OUT, arms

SIZES = (16384, 65536)
CHUNK = 65536


def concat(x, history, rows, info):
    n = len(rows) if isinstance(rows, np.ndarray) else rows.stop - rows.start
    result = np.empty((n, x.shape[1] + len(NAMES)), "f4")
    for i in range(0, n, CHUNK):
        end = min(i + CHUNK, n)
        z = (
            rows[i:end]
            if isinstance(rows, np.ndarray)
            else slice(rows.start + i, rows.start + end)
        )
        result[i:end, : x.shape[1]] = fit.prepare_x(x[z], info)
        np.log1p(history[z], out=result[i:end, x.shape[1] :])
        assert np.isfinite(result[i:end]).all()
    return result


def source(table, n, p):
    return table[
        np.repeat(np.digitize(n, fit.SIZE_BINS), n), np.digitize(p, fit.POS_BINS)
    ]


def run():
    if (OUT / "training.json").exists():
        return
    base = OUT / "raw/train"
    info = json.loads((base / "info.json").read_text())
    features = info["features"] + list(NAMES)
    x = np.load(base / "x.npy", mmap_mode="r")
    hist = np.load(OUT / "history-train.npy", mmap_mode="r")
    assert len(x) == len(hist)
    with np.load(base / "roster.npz") as z:
        ids, starts, y, pos = (z[k] for k in ("ids", "starts", "labels", "positions"))
    n = np.diff(starts)
    larger = arms()
    exposure = json.loads((TREE / "offset.json").read_text())["exposure"]
    m, c = np.array(exposure["click"]), np.array(exposure["count"])
    prior = (m.sum(0) + 3) / (c.sum(0) + 100)
    prob = np.clip((m + 100 * prior) / (c + 100), 0.0001, 0.9999)
    table = np.log(prob / (1 - prob))
    rep = dict(
        parameters=CONFIG,
        rounds=ROUNDS,
        base_features=x.shape[1],
        exact_features=len(NAMES),
        source_offset_table_sha256=digest(table),
        arms={},
    )
    cached = np.load(STORE / "train/x.npy", mmap_mode="r")
    with np.load(STORE / "train/roster.npz") as z:
        oids, os, oy, op = (z[k] for k in ("ids", "starts", "labels", "positions"))
    assert (
        info["features"]
        == json.loads((STORE / "train/info.json").read_text())["features"]
    )
    for size in SIZES:
        for arm in ARMS:
            pick = larger[arm] if size == 65536 else np.load(TREE / f"{arm}-fidx.npy")
            ii = np.searchsorted(ids, pick)
            np.testing.assert_array_equal(ids[ii], pick)
            if size == 16384:
                sample = pick[::193]
                ia = np.searchsorted(ids, sample)
                ib = np.searchsorted(oids, sample)
                np.testing.assert_array_equal(oids[ib], sample)
                ra = rows_of_feeds(starts[ia], n[ia])
                rb = rows_of_feeds(os[ib], np.diff(os)[ib])
                np.testing.assert_array_equal(x[ra], cached[rb])
                np.testing.assert_array_equal(y[ra], oy[rb])
                np.testing.assert_array_equal(pos[ra], op[rb])
            folder = OUT / f"{arm}-{size}"
            folder.mkdir(exist_ok=True)
            name = f"{arm}-{size}"
            measure = folder / "fit.json"
            path = folder / "model.lgb"
            if measure.exists() and path.exists():
                rep["arms"][name] = json.loads(measure.read_text())
                continue
            groups = n[ii]
            rows = rows_of_feeds(starts[ii], groups)
            labels = y[rows]
            offset = source(table, groups, pos[rows])
            tic = time.monotonic()
            print("fit", name, len(labels), flush=True)
            d = concat(x, hist, rows, info)
            ds = lgb.Dataset(
                d, label=labels, group=groups, feature_name=features, init_score=offset
            )
            model = lgb.train(CONFIG, ds, num_boost_round=ROUNDS)
            assert model.current_iteration() == ROUNDS
            work = path.with_suffix(".pending")
            model.save_model(work)
            work.replace(path)
            gain = model.feature_importance(importance_type="gain")
            record = dict(
                feeds=int(len(pick)),
                candidates=int(len(labels)),
                positive=int(labels.sum()),
                source_fidx_sha256=digest(pick),
                model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                history_relative_gain=float(gain[-len(NAMES) :].sum() / gain.sum()),
                fit_wall_seconds=time.monotonic() - tic,
            )
            json_out(measure, record)
            rep["arms"][name] = record
            print("trained", name, record, flush=True)
            del ds, d, model, offset, rows
            gc.collect()
    del x, hist, cached
    gc.collect()
    for s in ("val", "test"):
        base = fit.OUT / s
        info = json.loads((base / "info.json").read_text())
        assert info["features"] + list(NAMES) == features
        x = np.load(base / "x.npy", mmap_mode="r")
        hist = np.load(OUT / f"history-{s}.npy", mmap_mode="r")
        assert len(x) == len(hist)
        for size in SIZES:
            for arm in ARMS:
                root = OUT / f"{arm}-{size}"
                dest = root / f"{s}.npy"
                if dest.exists():
                    continue
                model = lgb.Booster(model_file=str(root / "model.lgb"))
                pred = np.empty(len(x), "f4")
                for i in range(0, len(x), CHUNK):
                    sl = slice(i, min(i + CHUNK, len(x)))
                    pred[sl] = model.predict(concat(x, hist, sl, info), num_threads=2)
                assert np.isfinite(pred).all()
                write_array(dest, pred)
        print("predicted", s, flush=True)
    for p in (OUT / "training.json", Path(__file__).with_name("training.json")):
        json_out(p, rep)


if __name__ == "__main__":
    run()
