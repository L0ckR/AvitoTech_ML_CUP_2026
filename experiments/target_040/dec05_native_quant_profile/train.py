"""Paired native-offset LambdaMART fits on the 42,429 early source slates."""

import gc
import json
from pathlib import Path
import time
import lightgbm as lgb
import numpy as np
from avito_ranker.data.flatten import read_flat
from ..dec04_readout.ridge import score
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_global_panel.train import CONFIG, ROUNDS
from ..dec05_history_choice.evaluate import teacher_members
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_teacher_gate.fit import source
from ..dec05_teacher_gate.offset_pool import exposure
from ..dec05_teacher_gate.trees import matrix, OUT as OLD
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .features import GEO, AMP, NAMES, OUT

MODES = ("geometry", "amplitude", "shuffled", "true")


def cols(mode):
    return GEO if mode == "geometry" else GEO + AMP if mode == "amplitude" else NAMES


def prepare(x, extra, perm, raw, mode):
    width = len(cols(mode))
    result = np.empty((len(raw), x.shape[1] + width), "f4")
    for i in range(0, len(raw), 65536):
        sl = slice(i, min(i + 65536, len(raw)))
        r = raw[sl]
        result[sl, : x.shape[1]] = x[r]
        result[sl, x.shape[1] :] = extra[r, :width]
        if mode == "shuffled":
            result[sl, x.shape[1] + len(GEO) :] = extra[perm[r], len(GEO) : width]
    return result


def predict(model, x, extra, perm, raw, mode, dtype="f4"):
    out = np.empty(len(raw), dtype)
    for i in range(0, len(raw), 65536):
        sl = slice(i, min(i + 65536, len(raw)))
        out[sl] = model.predict(prepare(x, extra, perm, raw[sl], mode), num_threads=2)
    assert np.isfinite(out).all()
    return out


def run():
    if (OUT / "training.json").exists():
        return
    rep = dict(
        parameters=CONFIG,
        rounds=ROUNDS,
        base_model_sha256=blend.sha256(OLD / "residual.lgb"),
        source_control={},
        arms={},
    )
    tab, raw, y, role, prob, canonical = source()
    x, n, base, names, rows = matrix("train", tab, raw)
    np.testing.assert_array_equal(read_flat("train", "cand_target")[rows], y)
    del raw
    n = n.astype("i8")
    off = n.cumsum() - n
    g = np.repeat(np.arange(len(n)), n)
    cal = role == 0
    held = role == 1
    users = tab["user_id"].to_numpy()
    assert not np.isin(users[cal & (users > 0)], users[held & (users > 0)]).any()
    assert cal.sum() == 42429 and held.sum() == 22972
    fix = exposure(tab, role, prob, n, off, g)
    selected = np.flatnonzero(cal[g])
    testrows = np.flatnonzero(held[g])
    tf = tab["feed_id"].to_numpy()
    p = prob[held]
    roles = canonical["split"]
    rep.update(
        source_roles=roles,
        fit=int(cal.sum()),
        control=int(held.sum()),
        source_fidx_sha256=digest(tab["fidx"].to_numpy().astype("<i8")),
    )
    hsize = n[held]
    hy = y[testrows]
    extra = np.load(OUT / "train.npy", mmap_mode="r")
    perm = np.load(OUT / "train-perm.npy", mmap_mode="r")
    old = lgb.Booster(model_file=str(OLD / "residual.lgb"))
    assert names == old.feature_name()
    baseline = base[testrows] + old.predict(x[testrows], num_threads=2)
    rp = {}
    hc = {
        "all": np.ones_like(p, dtype=bool),
        "low": p < 0.25,
        "mixed": (p >= 0.25) & (p < 0.8),
        "high": p >= 0.8,
    }
    for mode in ("baseline", *MODES):
        if mode == "baseline":
            pred = baseline
        else:
            path = OUT / f"{mode}.lgb"
            record = OUT / f"{mode}-fit.json"
            fields = names + list(cols(mode))
            if not (path.exists() and record.exists()):
                start = time.monotonic()
                print("fit", mode, len(selected), len(fields), flush=True)
                d = prepare(x, extra, perm, selected, mode)
                ds = lgb.Dataset(
                    d,
                    label=y[selected],
                    group=n[cal],
                    feature_name=fields,
                    init_score=(fix + base)[selected],
                )
                m = lgb.train(CONFIG, ds, num_boost_round=ROUNDS)
                assert m.current_iteration() == ROUNDS
                tmp = path.with_suffix(".pending")
                m.save_model(tmp)
                tmp.replace(path)
                imp = (
                    m.feature_importance(importance_type="gain")
                    / m.feature_importance(importance_type="gain").sum()
                )
                json_out(
                    record,
                    dict(
                        columns=fields,
                        added_gain={
                            k: float(v)
                            for k, v in zip(cols(mode), imp[-len(cols(mode)) :])
                        },
                        seconds=time.monotonic() - start,
                    ),
                )
                del ds, d, m
                gc.collect()
            rep["arms"][mode] = json.loads(record.read_text())
            m = lgb.Booster(model_file=str(path))
            pred = base[testrows] + predict(
                m, x, extra, perm, testrows, mode, dtype="f8"
            )
            del m
        write_array(OUT / f"{mode}-source-control.npy", pred)
        rp[mode] = v = score(hsize, hy, pred)
        rep["source_control"][mode] = {
            k: dict(feeds=int(ix.sum()), ndcg=float(v[ix].mean()))
            for k, ix in hc.items()
        }
    reference = json.loads((OLD / "results.json").read_text())
    np.testing.assert_allclose(
        rep["source_control"]["baseline"]["all"]["ndcg"],
        reference["source_control"]["residual"]["all"],
        rtol=0,
        atol=2e-8,
    )
    rep["source_paired"] = {}
    for other in ("baseline", "geometry", "amplitude", "shuffled"):
        rep["source_paired"][other] = {
            k: blend.pair(rp["true"][ix], rp[other][ix], users[held][ix], tf[held][ix])
            for k, ix in hc.items()
        }
    del x, extra, perm, fix, rp
    gc.collect()
    v, _, _, t, _, _, _ = split_data()
    for s, tab in (("val", v), ("test", t)):
        x, n, base, fields, rows = matrix(s, tab, teacher_members(s))
        np.testing.assert_array_equal(rows, np.arange(len(rows)))
        assert fields == names
        extra = np.load(OUT / f"{s}.npy", mmap_mode="r")
        perm = np.load(OUT / f"{s}-perm.npy", mmap_mode="r")
        assert len(x) == len(extra)
        write_array(OUT / f"native-{s}.npy", base)
        for mode in ("baseline", *MODES):
            dest = OUT / f"{mode}-{s}.npy"
            if dest.exists():
                continue
            if mode == "baseline":
                pred = base + old.predict(x, num_threads=2).astype("f4")
            else:
                pred = base + predict(
                    lgb.Booster(model_file=str(OUT / f"{mode}.lgb")),
                    x,
                    extra,
                    perm,
                    rows,
                    mode,
                )
            write_array(dest, pred)
        del x, extra, perm
        gc.collect()
        print("predicted", s, flush=True)
    for path in (OUT / "training.json", Path(__file__).with_name("training.json")):
        json_out(path, rep)


if __name__ == "__main__":
    run()
