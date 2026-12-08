"""Fit equal-size native-offset trees on the same permitted source labels."""

import gc
import json
from pathlib import Path
import time

import lightgbm as lgb
import numpy as np
from avito_ranker.data.flatten import read_flat, read_feeds
from ..dec04_readout.ridge import score
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_global_panel.train import CONFIG, ROUNDS
from ..dec05_history_choice.evaluate import teacher_members
from ..dec05_teacher_gate.fit import source
from ..dec05_teacher_gate.offset_pool import exposure
from ..dec05_teacher_gate.trees import matrix, OUT as TREE
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .features import COMMON, EXTRA, MODES, OUT
from . import audit


def joined(x, extra, rows, mode):
    cols = len(COMMON) if mode == "marginals" else len(COMMON) + len(EXTRA)
    out = np.empty((len(rows), x.shape[1] + cols), "f4")
    for i in range(0, len(rows), 65536):
        sl = slice(i, min(i + 65536, len(rows)))
        rr = rows[sl]
        out[sl, : x.shape[1]] = x[rr]
        out[sl, x.shape[1] : x.shape[1] + len(COMMON)] = extra[rr, : len(COMMON)]
        if mode != "marginals":
            start = len(COMMON) if mode == "true" else len(COMMON) + len(EXTRA)
            out[sl, x.shape[1] + len(COMMON) :] = extra[rr, start : start + len(EXTRA)]
    return out


def predict(model, x, extra, rows, mode, base):
    out = np.empty(len(rows), "f4")
    for i in range(0, len(rows), 65536):
        sl = slice(i, min(i + 65536, len(rows)))
        r = rows[sl]
        out[sl] = base[r] + model.predict(
            joined(x, extra, r, mode), num_threads=2
        ).astype("f4")
    return out


def run():
    if (OUT / "training.json").exists():
        return
    check = audit.run()
    tab, raw, y, role, prob, canonical = source()
    x, n, base, names, rows = matrix("train", tab, raw)
    np.testing.assert_array_equal(y, read_flat("train", "cand_target")[rows])
    del raw
    n = n.astype("i8")
    g = np.repeat(np.arange(len(n)), n)
    cal = role == 0
    held = role == 1
    users = tab["user_id"].to_numpy()
    feeds = tab["feed_id"].to_numpy()
    assert (
        cal.sum() == 42429
        and held.sum() == 22972
        and not np.isin(users[cal & (users > 0)], users[held & (users > 0)]).any()
    )
    assert (
        digest(tab["fidx"].to_numpy().astype("<i8"))
        == json.loads((OUT / "train-features.json").read_text())["fidx_sha256"]
    )
    init = exposure(tab, role, prob, n, n.cumsum() - n, g) + base
    selected = np.flatnonzero(cal[g])
    testrows = np.flatnonzero(held[g])
    extra = np.load(OUT / "train.npy", mmap_mode="r")
    assert len(extra) == len(x)
    rep = dict(
        raw_row_audit=check,
        parameters=CONFIG,
        rounds=ROUNDS,
        base_sha256=blend.sha256(TREE / "residual.lgb"),
        arms={},
        source_control={},
        source_pairs={},
        fit_slates=int(cal.sum()),
        source_hold_slates=int(held.sum()),
        source_role_ids=canonical["split"]["role_feed_id_sha256"],
    )
    old = lgb.Booster(model_file=str(TREE / "residual.lgb"))
    assert names == old.feature_name()
    p = prob[held]
    means = {}
    cl = dict(
        all=np.ones(len(p), bool),
        low=p < 0.25,
        mixed=(p >= 0.25) & (p < 0.8),
        high=p >= 0.8,
    )
    for mode in ("baseline", *MODES):
        if mode == "baseline":
            pred = base[testrows] + old.predict(x[testrows], num_threads=2)
        else:
            path = OUT / f"{mode}.lgb"
            receipt = OUT / f"{mode}-fit.json"
            if not (path.exists() and receipt.exists()):
                start = time.monotonic()
                cols = (
                    names + list(COMMON) + (list(EXTRA) if mode != "marginals" else [])
                )
                print("fit", mode, len(selected), len(cols), flush=True)
                values = joined(x, extra, selected, mode)
                ds = lgb.Dataset(
                    values,
                    group=n[cal],
                    label=y[selected],
                    init_score=init[selected],
                    feature_name=cols,
                )
                model = lgb.train(CONFIG, ds, num_boost_round=ROUNDS)
                assert model.current_iteration() == ROUNDS
                tmp = path.with_suffix(".pending")
                model.save_model(tmp)
                tmp.replace(path)
                gain = model.feature_importance(importance_type="gain")
                gain = gain / gain.sum()
                json_out(
                    receipt,
                    dict(
                        fields=cols,
                        added_gain=dict(
                            zip(cols[len(names) :], gain[len(names) :].tolist())
                        ),
                        seconds=time.monotonic() - start,
                    ),
                )
                del ds, values, model
                gc.collect()
            rep["arms"][mode] = json.loads(receipt.read_text())
            pred = predict(
                lgb.Booster(model_file=str(path)), x, extra, testrows, mode, base
            )
        write_array(OUT / f"{mode}-source-control.npy", pred)
        means[mode] = per = score(n[held], y[testrows], pred)
        rep["source_control"][mode] = {k: float(per[a].mean()) for k, a in cl.items()}
    for mode in ("baseline", "marginals", "shuffled"):
        rep["source_pairs"][mode] = {
            k: blend.pair(
                means["true"][a], means[mode][a], users[held][a], feeds[held][a]
            )
            for k, a in cl.items()
        }
    del x, extra, init
    gc.collect()
    for s in ("val", "test"):
        tab = read_feeds(s)
        x, n, base, fields, rows = matrix(s, tab, teacher_members(s))
        assert fields == names
        np.testing.assert_array_equal(rows, np.arange(len(rows)))
        extra = np.load(OUT / f"{s}.npy", mmap_mode="r")
        assert len(extra) == len(x)
        write_array(OUT / f"native-{s}.npy", base)
        for mode in ("baseline", *MODES):
            if mode == "baseline":
                pred = base + old.predict(x, num_threads=2).astype("f4")
            else:
                pred = predict(
                    lgb.Booster(model_file=str(OUT / f"{mode}.lgb")),
                    x,
                    extra,
                    rows,
                    mode,
                    base,
                )
            write_array(OUT / f"{mode}-{s}.npy", pred)
        del x, extra
        gc.collect()
    for path in (OUT / "training.json", Path(__file__).with_name("training.json")):
        json_out(path, rep)


if __name__ == "__main__":
    run()
