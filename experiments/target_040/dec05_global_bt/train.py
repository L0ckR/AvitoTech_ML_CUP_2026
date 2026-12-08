"""Matched Bradley–Terry control with randomized or adjacent-position negative pairs."""

import gc
import json
import numpy as np
from scipy.special import expit
import lightgbm as lgb
from avito_ranker.data.flatten import rows_of_feeds
from ..dec04_exposure import fit
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_global_panel.panel import OUT as GLOBAL, STORE
from ..dec05_global_panel.train import CONFIG, ROUNDS
from ..fdx_pilot.train import write_array

OUT = GLOBAL.parent / "dec05_global_bt"
ARMS = ("adapted", "uniform")
MODES = ("uniform_pairs", "adjacent_pairs")
SEED = 512809
K = 8
SCALE = 64.0


def load_source(arm):
    manifest = json.loads((GLOBAL / "panel.json").read_text())
    ids = np.load(GLOBAL / f"{arm}-fidx.npy")
    assert digest(ids.astype("<i8")) == manifest["arms"][arm]["fidx_sha256"]
    with np.load(STORE / "train/roster.npz") as f:
        ix = np.searchsorted(f["ids"], ids)
        np.testing.assert_array_equal(f["ids"][ix], ids)
        off = f["starts"]
        n = np.diff(off)[ix]
        rows = rows_of_feeds(off[ix], n)
        y = f["labels"][rows]
        pos = f["positions"][rows]
    info = json.loads((STORE / "train/info.json").read_text())
    x = fit.prepare_x(np.load(STORE / "train/x.npy", mmap_mode="r"), info, rows)
    rec = json.loads((GLOBAL / "offset.json").read_text())["exposure"]
    click, count = np.array(rec["click"]), np.array(rec["count"])
    prior = (click.sum(0) + 3) / (count.sum(0) + 100)
    prob = np.clip((click + 100 * prior) / (count + 100), 0.0001, 0.9999)
    offset = np.log(prob / (1 - prob))[
        np.repeat(np.digitize(n, fit.SIZE_BINS), n), np.digitize(pos, fit.POS_BINS)
    ]
    return x, n, y, pos, offset, info["features"]


def matched_pairs(n, y, pos):
    rng = np.random.default_rng(SEED)
    neg = {mode: [] for mode in MODES}
    left = []
    weight = []
    skip = 0
    for start, length in zip(n.cumsum() - n, n):
        label = y[start : start + length]
        positives = np.flatnonzero(label)
        zeros = np.flatnonzero(label == 0)
        if not len(positives) or not len(zeros):
            skip += 1
            continue
        take = min(K, len(zeros))
        for click in positives:
            tie = rng.random(len(zeros))
            rand = np.argsort(tie, kind="stable")[:take]
            distance = np.abs(pos[start + zeros].astype("i8") - int(pos[start + click]))
            close = np.lexsort((tie, distance))[:take]
            left.append(np.full(take, start + click, "i4"))
            neg["uniform_pairs"].append((start + zeros[rand]).astype("i4"))
            neg["adjacent_pairs"].append((start + zeros[close]).astype("i4"))
        weight.extend([SCALE / (take * len(positives))] * (take * len(positives)))
    positive_rows = np.concatenate(left)
    w = np.asarray(weight, "f8")
    right = {mode: np.concatenate(v) for mode, v in neg.items()}
    for r in right.values():
        np.testing.assert_array_equal(y[r], 0)
        np.testing.assert_array_equal(y[positive_rows], 1)
        np.testing.assert_array_equal(
            np.searchsorted(n.cumsum(), positive_rows, side="right"),
            np.searchsorted(n.cumsum(), r, side="right"),
        )
    assert abs(w.sum() - SCALE * (len(n) - skip)) < 1e-7
    return positive_rows, right, w, skip


def custom_objective(positive_rows, r, w, offset, corrected):
    gap = offset[positive_rows] - offset[r] if corrected else 0.0

    def objective(predictions, dataset):
        residual = expit(-(predictions[positive_rows] - predictions[r] + gap))
        deriv = w * residual
        diag = deriv * (1 - residual)
        gradient = np.bincount(
            r, weights=deriv, minlength=len(predictions)
        ) - np.bincount(positive_rows, weights=deriv, minlength=len(predictions))
        hessian = np.bincount(
            positive_rows, weights=diag, minlength=len(predictions)
        ) + np.bincount(r, weights=diag, minlength=len(predictions))
        return gradient, hessian

    return objective


def smoke(positive_rows, r, w, offset):
    keep = positive_rows < 512
    positive_rows, r, w = positive_rows[keep].copy(), r[keep].copy(), w[keep].copy()
    size = 1 + int(max(positive_rows.max(), r.max()))
    offset = offset[:size]
    s = np.random.default_rng(SEED).normal(0, 0.3, size)
    records = {}
    for correction in (False, True):
        obj = custom_objective(positive_rows, r, w, offset, correction)
        gap = offset[positive_rows] - offset[r] if correction else 0.0

        def loss(v):
            return (w * np.logaddexp(0, -(v[positive_rows] - v[r] + gap))).sum()

        grad, hess = obj(s, None)
        assert np.all(hess >= 0)
        assert abs(grad.sum()) < 1.0e-10
        np.testing.assert_allclose(obj(s + 4, None)[0], grad, atol=2e-12, rtol=0)
        checks = np.unique(np.r_[positive_rows[:20], r[:20]])
        err_g = err_h = 0.0
        for k in checks:
            delta = np.zeros(size)
            delta[k] = 1.0e-4
            est_g = (loss(s + delta) - loss(s - delta)) / (2 * delta[k])
            est_h = (obj(s + delta, None)[0][k] - obj(s - delta, None)[0][k]) / (
                2 * delta[k]
            )
            err_g = max(err_g, abs(grad[k] - est_g))
            err_h = max(err_h, abs(hess[k] - est_h))
        assert err_g < 1.0e-6 and err_h < 1.0e-6
        records[str(correction)] = dict(
            coordinates=len(checks),
            pairs=len(positive_rows),
            max_gradient_error=err_g,
            max_diagonal_error=err_h,
        )
    return records


def train(arm):
    x, n, y, pos, offset, features = load_source(arm)
    positive_rows, right, w, skip = matched_pairs(n, y, pos)
    desc = dict(
        feeds=len(n),
        rows=len(y),
        usable_slates=len(n) - skip,
        pairs=len(positive_rows),
        per_click_cap=K,
        slate_weight=SCALE,
        seed=SEED,
        pair_diagnostics={},
        source_fidx_sha256=digest(np.load(GLOBAL / f"{arm}-fidx.npy").astype("<i8")),
    )
    ds = lgb.Dataset(x, label=y, group=n, feature_name=features, free_raw_data=False)
    area = OUT / arm
    area.mkdir(exist_ok=True)
    for mode, r in right.items():
        dist = np.abs(pos[positive_rows].astype("i8") - pos[r].astype("i8"))
        gap = offset[positive_rows] - offset[r]
        desc["pair_diagnostics"][mode] = dict(
            left_sha256=digest(positive_rows),
            right_sha256=digest(r),
            weight_sha256=digest(w),
            mean_slot_gap=float(np.average(dist, weights=w)),
            median_slot_gap=float(np.median(dist)),
            fraction_within_two=float(np.mean(dist <= 2)),
            mean_abs_logit_gap=float(np.average(np.abs(gap), weights=w)),
            finite_differences=smoke(positive_rows, r, w, offset),
        )
        for corrected in (False, True):
            name = mode + ("-offset" if corrected else "-base")
            model_file = area / f"{name}.lgb"
            if model_file.exists():
                continue
            print(
                "fit",
                arm,
                name,
                len(positive_rows),
                round(float(np.average(dist, weights=w)), 2),
                flush=True,
            )
            params = {
                **CONFIG,
                "objective": custom_objective(positive_rows, r, w, offset, corrected),
            }
            model = lgb.train(params, ds, num_boost_round=ROUNDS)
            assert model.current_iteration() == ROUNDS
            work = model_file.with_suffix(".pending")
            model.save_model(work)
            work.replace(model_file)
            del model
            gc.collect()
    json_out(area / "train.json", desc)
    print("complete", arm, flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    for arm in ARMS:
        if not (OUT / arm / "train.json").exists():
            train(arm)
    for split in ("val", "test"):
        area = fit.OUT / split
        info = json.loads((area / "info.json").read_text())
        x = fit.prepare_x(np.load(area / "x.npy", mmap_mode="r"), info)
        for arm in ARMS:
            dest = OUT / arm
            for mode in MODES:
                for correction in ("base", "offset"):
                    name = f"{mode}-{correction}"
                    p = dest / f"{name}-{split}.npy"
                    if p.exists():
                        continue
                    m = lgb.Booster(model_file=str(dest / f"{name}.lgb"))
                    v = m.predict(x, num_threads=2, raw_score=True).astype("f4")
                    assert np.isfinite(v).all()
                    write_array(p, v)
        print("predicted", split, flush=True)
        del x
        gc.collect()


if __name__ == "__main__":
    main()
