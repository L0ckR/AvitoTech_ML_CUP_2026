"""Measure native and OOF-adapted model additions on all candidates with official NDCG."""

from pathlib import Path
import argparse
import json
import numpy as np
import polars as pl
from catboost import Pool, CatBoostRanker

from .stage import HERE, WORK
from ..balanced_topic_trials.stage import current
from ..organic_choices.evaluate import baselines
from ..choice_expert.evaluate import (
    FIT_END,
    TUNE_END,
    BINS,
    components,
    ranked_metrics,
    official_scorer,
    transfer,
)
from ..cross_category_audience.evaluate import combine


def raw_inputs():
    key, base = current()
    raw, fit, _, _, _ = baselines()
    assert key.equals(raw.select("feed_id", "item_id"))
    with np.load("/tmp/avito-choice-expert/val.npz") as val:
        f = np.repeat(val["feed"], np.diff(val["offset"]))
        assert np.array_equal(val["item"], raw["item_id"])
        assert np.array_equal(val["target"], raw["target"])
        assert np.array_equal(f, raw["feed_id"])
    x = np.load(WORK / "val/x.npy", mmap_mode="r")
    return raw, fit, base, x


def native(arm, x):
    if arm == "no_source":
        return None
    m = CatBoostRanker().load_model(str(WORK / arm / "ranker.cbm"))
    return m.predict(x, thread_count=4).astype("f4")


def blend(base, src, y, f, fit):
    if src is None:
        return base, {}
    return combine(base.astype("f8"), [src], y, fit, f)


def measure(raw, base, scores):
    f, i, y, t = [
        raw[k].to_numpy() for k in ("feed_id", "item_id", "target", "timestamp")
    ]
    bins = json.loads(BINS.read_text())["bins"]
    reference = official_scorer()
    waves = {}
    for w, m in [("early", (t > FIT_END) & (t <= TUNE_END)), ("late", t > TUNE_END)]:
        ff, ii, yy = f[m], i[m], y[m]
        st, n = components(ff)
        ref, prior = ranked_metrics(base[m], ff, ii, yy)
        out = {"base": float(ref.mean()), "feeds": len(n), "scores": {}}
        for k, values in scores.items():
            nd, tp = ranked_metrics(values[m], ff, ii, yy)
            d = nd - ref
            official = reference(
                pl.DataFrame(dict(feed_id=ff, target=yy, score=values[m]))
            )["ndcg"]
            np.testing.assert_allclose(official, nd.mean(), atol=1e-12, rtol=0)
            out["scores"][k] = dict(
                ndcg=official,
                delta=float(d.mean()),
                weighted=transfer(d, n, bins),
                first_fixed=int(((yy[tp] > 0) & (yy[prior] == 0)).sum()),
                first_lost=int(((yy[tp] == 0) & (yy[prior] > 0)).sum()),
                segments=[
                    float(d[g].mean())
                    for g in (n <= 50, (n >= 51) & (n <= 119), n >= 120)
                ],
            )
        waves[w] = out
    return waves


def correction(arm, features, y, f, fit, offset, path=None):
    xx = features[fit]
    labels = y[fit]
    group = f[fit]
    st, sz = components(group)
    scale = np.add.reduceat(labels.astype("i4"), st)
    assert np.min(scale) > 0
    pool = Pool(
        xx,
        labels,
        group_id=group,
        baseline=offset[fit],
        group_weight=np.repeat(1.0 / scale, sz),
        thread_count=4,
    )
    m = CatBoostRanker(
        iterations=32,
        depth=4,
        learning_rate=0.055,
        loss_function="QuerySoftMax",
        l2_leaf_reg=22.0,
        random_seed=93913,
        border_count=32,
        random_strength=0.75,
        verbose=False,
        allow_writing_files=False,
        thread_count=4,
        bootstrap_type="Bernoulli",
        subsample=0.75,
        sampling_unit="Group",
    )
    m.fit(pool)
    if path:
        m.save_model(str(path))
    return m.predict(features, thread_count=4).astype("f4")


def adapt(arm, x, base, src, raw, fit):
    f, i, t, y, u = [
        raw[k].to_numpy()
        for k in ["feed_id", "item_id", "timestamp", "target", "user_id"]
    ]
    st, n = components(f)
    cut = np.quantile(t[st][fit[st]], 0.7, method="lower")
    inner = fit & (t <= cut)
    hold = fit & (t > cut)
    inner &= ~np.isin(u, np.unique(u[hold & (u > 0)]))
    known = np.unique(u[inner & (u > 0)])
    assert not np.intersect1d(known, u[hold & (u > 0)]).size
    features = np.column_stack((x, base, *([src] if src is not None else [])))
    prior, _ = blend(base, src, y, f, inner)
    addition = correction(arm, features, y, f, inner, prior)
    ref, _ = ranked_metrics(prior[hold], f[hold], i[hold], y[hold])
    record = {}
    for weight in (0.0, 0.25, 0.5, 1.0):
        val = (prior[hold] + weight * addition[hold]).astype("f4")
        nd, _ = ranked_metrics(val, f[hold], i[hold], y[hold])
        record[weight] = float((nd - ref).mean())
    best = max(record, key=record.get)
    final_prior, coefs = blend(base, src, y, f, fit)
    dest = WORK / arm
    dest.mkdir(exist_ok=True)
    additional = correction(
        arm, features, y, f, fit, final_prior, path=dest / "adaptation.cbm"
    )
    packed = dict(
        weight=best,
        gains=record,
        fit_feeds=int(len(np.unique(f[inner]))),
        hold_feeds=int(len(np.unique(f[hold]))),
        full_fit_feeds=int(len(np.unique(f[fit]))),
        prior=coefs,
    )
    return (final_prior + best * additional).astype("f4"), packed


def main(arm, do_adapt):
    raw, fit, base, x = raw_inputs()
    src = native(arm, x)
    f, y = (raw[k].to_numpy() for k in ("feed_id", "target"))
    direct, coeff = blend(base, src, y, f, fit)
    scores = {"direct": direct}
    if src is not None:
        scores["standalone"] = src
    receipt = {"arm": arm, "coef": coeff}
    if do_adapt:
        scores["adapted"], receipt["adaptation"] = adapt(arm, x, base, src, raw, fit)
    receipt["waves"] = measure(raw, base, scores)
    (HERE / (arm + ("-all.json" if do_adapt else "-direct.json"))).write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )
    print(
        arm,
        {
            w: {k: round(v["delta"], 7) for k, v in info["scores"].items()}
            for w, info in receipt["waves"].items()
        },
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "arm",
        choices=[
            "control64",
            "stream512",
            "all512",
            "gpu-all512",
            "gpu-control64",
            "no_source",
        ],
    )
    p.add_argument("--adapt", action="store_true")
    args = p.parse_args()
    main(args.arm, args.adapt)
