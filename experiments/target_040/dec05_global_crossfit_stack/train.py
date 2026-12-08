"""Fit matched LambdaMART increments with or without the out-of-buyer opposite E125 offset."""

import gc
import json
from pathlib import Path
import time
import lightgbm as lgb
import numpy as np
from avito_ranker.data.flatten import rows_of_feeds
from avito_ranker.metrics import ndcg_per_feed
from ..dec04_bounded_features.covis import NAMES
from ..dec04_exposure import fit
from ..dec04_terminal.teacher import normalize
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_global_panel.panel import ARMS, OUT as TREE
from ..dec05_global_panel.train import CONFIG, ROUNDS
from ..dec05_global_scaled_history.train import CHUNK, concat, source
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .source import OUT, BANK

MODES = ("plain", "residual")


def run():
    if (OUT / "training.json").exists():
        return
    base = BANK / "raw/train"
    info = json.loads((base / "info.json").read_text())
    features = info["features"] + list(NAMES)
    x = np.load(base / "x.npy", mmap_mode="r")
    hist = np.load(BANK / "history-train.npy", mmap_mode="r")
    with np.load(base / "roster.npz") as z:
        ids, starts, y, pos = (z[k] for k in ("ids", "starts", "labels", "positions"))
    exposure = json.loads((TREE / "offset.json").read_text())["exposure"]
    m, c = np.array(exposure["click"]), np.array(exposure["count"])
    prior = (m.sum(0) + 3) / (c.sum(0) + 100)
    prob = np.clip((m + 100 * prior) / (c + 100), 0.0001, 0.9999)
    tab = np.log(prob / (1 - prob))
    assert (
        digest(tab)
        == json.loads((BANK / "training.json").read_text())[
            "source_offset_table_sha256"
        ]
    )
    rep = dict(
        parameters=CONFIG,
        rounds=ROUNDS,
        base_features=x.shape[1],
        exact_features=len(NAMES),
        exposure_sha256=digest(tab),
        teacher_within_feed_sd_units=1.0,
        arms={},
    )
    for arm in ARMS:
        folder = OUT / arm
        pick = np.load(folder / "fidx.npy")
        ii = np.searchsorted(ids, pick)
        np.testing.assert_array_equal(ids[ii], pick)
        groups = np.diff(starts)[ii]
        rows = rows_of_feeds(starts[ii], groups)
        labels = y[rows]
        position = source(tab, groups, pos[rows])
        raw = np.load(folder / "opposite-source.npy")
        assert len(raw) == len(rows)
        znet = normalize(raw, groups).astype("f8")
        assert np.isfinite(znet).all()
        receipt = json.loads((folder / "source.json").read_text())
        assert (
            digest(raw) == receipt["predictions_sha256"]
            and digest(pick) == receipt["heldout_sha256"]
        )
        rep["arms"][arm] = {}
        ds = None
        for mode in MODES:
            path = folder / f"{mode}.lgb"
            record = folder / f"{mode}-fit.json"
            if path.exists() and record.exists():
                rep["arms"][arm][mode] = json.loads(record.read_text())
                continue
            tic = time.monotonic()
            print("fit", arm, mode, len(pick), len(rows), flush=True)
            if ds is None:
                d = concat(x, hist, rows, info)
                pi = np.linspace(0, len(rows) - 1, 97, dtype="i8")
                probe = d[pi].copy()
                ds = lgb.Dataset(
                    d,
                    label=labels,
                    group=groups,
                    feature_name=features,
                    params=CONFIG,
                    free_raw_data=True,
                ).construct()
                del d
                gc.collect()
            initial = position if mode == "plain" else position + znet
            ds.set_init_score(initial)
            model = lgb.train(
                CONFIG, ds, num_boost_round=ROUNDS, keep_training_booster=True
            )
            assert model.current_iteration() == ROUNDS
            increment = model.predict(probe, raw_score=True, num_threads=2)
            expected = increment + initial[pi]
            observed = []

            def audit(scores, _train_data):
                observed.append(float(np.max(np.abs(scores[pi] - expected))))
                return "initial_plus_increment_max_error", observed[-1], False

            model.eval_train(audit)
            assert len(observed) == 1 and observed[0] < 2e-6, observed
            tmp = path.with_suffix(".pending")
            model.save_model(tmp)
            tmp.replace(path)
            del model
            gc.collect()
            r = dict(
                feeds=len(pick),
                candidates=len(rows),
                positive=int(labels.sum()),
                source_fidx_sha256=digest(pick),
                initial_sha256=digest(initial),
                source_teacher_out_of_buyer_ndcg=float(
                    ndcg_per_feed(raw, labels, groups.cumsum() - groups, groups).mean()
                ),
                max_error_training_logit_equals_init_plus_raw_lgb_increment=observed[0],
                model_sha256=blend.sha256(path),
                seconds=time.monotonic() - tic,
            )
            json_out(record, r)
            rep["arms"][arm][mode] = r
            print("trained", arm, mode, r, flush=True)
        del ds, rows, labels, znet, raw
        gc.collect()
    del x, hist
    gc.collect()
    for s in ("val", "test"):
        base = fit.OUT / s
        info = json.loads((base / "info.json").read_text())
        assert info["features"] + list(NAMES) == features
        x = np.load(base / "x.npy", mmap_mode="r")
        hist = np.load(BANK / f"history-{s}.npy", mmap_mode="r")
        for arm in ARMS:
            folder = OUT / arm
            for mode in MODES:
                dest = folder / f"{mode}-{s}.npy"
                if dest.exists():
                    continue
                model = lgb.Booster(model_file=str(folder / f"{mode}.lgb"))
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
