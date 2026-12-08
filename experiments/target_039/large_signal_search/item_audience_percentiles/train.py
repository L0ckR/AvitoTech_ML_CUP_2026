"""Train equal-budget pairwise boosted models on real within-slate preference pairs."""

import hashlib
import numpy as np
import polars as pl
import lightgbm as lgb
from scipy.special import expit
from .bank import HERE, WORK, write
from ..witness_choice.learn import STATIC
from ..paired_response_transfer.run import pairs, judge
from ..balanced_topic_trials.stage import current
from ..organic_choices.evaluate import baselines
from ..choice_expert.evaluate import FIT_END, TUNE_END, components, ranked_metrics
from ..cross_category_audience.evaluate import combine
from ..all_shards_boost.evaluate import measure

ARMS = ["raw", "common", "true", "placebo"]


def features(split, arm, ix=None):
    a = np.load(WORK / f"{split}-common.npy", mmap_mode="r")
    if arm == "raw":
        a = a[:, : len(STATIC)]
    if ix is not None:
        a = a[ix]
    if arm in ["true", "placebo"]:
        b = np.load(WORK / f"{split}-{arm}.npy", mmap_mode="r")
        if ix is not None:
            b = b[ix]
        a = np.column_stack((a, b))
    return np.asarray(a, dtype="f4", order="C")


def fit(x, left, right, mass, steps, initial=None):
    # Only rows in at least one training comparison enter this Dataset.
    ids = np.unique(np.r_[left, right])
    pos = np.searchsorted(ids, left)
    neg = np.searchsorted(ids, right)
    m = mass.astype(float) / mass.mean()
    offset = np.zeros(len(ids)) if initial is None else initial[ids].astype(float)

    def objective(pred, data):
        s = offset + pred
        p = expit(s[neg] - s[pos])
        g = m * p
        h = m * p * (1 - p)
        grad = np.bincount(neg, weights=g, minlength=len(ids)) - np.bincount(
            pos, weights=g, minlength=len(ids)
        )
        hess = np.bincount(neg, weights=h, minlength=len(ids)) + np.bincount(
            pos, weights=h, minlength=len(ids)
        )
        return grad, hess

    d = lgb.Dataset(
        x[ids],
        label=np.zeros(len(ids), "f4"),
        params={"max_bin": 47, "min_data_in_leaf": 200},
        free_raw_data=True,
    )
    model = lgb.train(
        dict(
            objective=objective,
            learning_rate=0.06,
            num_leaves=19,
            max_bin=47,
            min_data_in_leaf=200,
            feature_fraction=1.0,
            bagging_fraction=1.0,
            lambda_l2=3.0,
            num_threads=3,
            force_col_wise=True,
            verbose=-1,
            deterministic=True,
            seed=1191,
        ),
        d,
        num_boost_round=steps,
    )
    return model


def main():
    src = pl.read_parquet(WORK / "production-keys.parquet")
    val = pl.read_parquet(WORK / "val-keys.parquet")
    trainpairs = np.load(WORK / "pairs.npz")
    L, R, M = [trainpairs["train_" + s] for s in ["win", "lose", "mass"]]
    hl, hr, hm = [trainpairs["held_" + s] for s in ["win", "lose", "mass"]]
    fingerprint = hashlib.sha256(b"".join((HERE / k).read_bytes() for k in ("native.cpp", "features.py", "train.py"))).hexdigest()[:12]
    source_scores = {}
    source_check = {}
    for arm in ARMS:
        source_file = WORK / f"source-{arm}-{fingerprint}.npz"
        if source_file.exists():
            saved = np.load(source_file)
            source_scores[arm] = saved["val"]
            source_check[arm] = judge(saved["held_margin"], hm)
            continue
        x = features("production", arm)
        model = fit(x, L, R, M, 80)
        pred = model.predict(x, num_threads=3)
        margin = pred[hl] - pred[hr]
        v = model.predict(features("val", arm), num_threads=3).astype("f4")
        model.save_model(str(WORK / f"source-{arm}.txt"))
        np.savez(source_file, held_margin=margin.astype("f4"), val=v)
        source_scores[arm] = v
        source_check[arm] = judge(margin, hm)
        print("source", arm, source_check[arm], flush=True)
    d, ok, _, _, _ = baselines()
    key, b = current()
    cols = ["feed_id", "item_id", "target"]
    assert key.equals(d.select(cols[:2])) and val.select(cols).cast(
        d.select(cols).schema
    ).equals(d.select(cols))
    ff, i, y, t, u = [
        d[k].to_numpy()
        for k in ["feed_id", "item_id", "target", "timestamp", "user_id"]
    ]
    st, sz = components(ff)
    inner_start = np.sort(t[st][ok[st]])[ok[st].sum() * 2 // 3]
    calib = ok & (t >= inner_start)
    earlyfit = ok & (t < inner_start) & ~np.isin(u, u[calib & (u > 0)])
    warm = pairs(d, earlyfit, 65245)
    assert len(np.unique(ff[earlyfit])) == 5006
    logits = {}
    pairscores = {}
    for arm in ARMS:
        z = features("val", arm)
        x = np.column_stack((z, source_scores[arm]))
        model = fit(x, *warm[:3], 42, initial=b)
        logits[arm] = model.predict(x, num_threads=3).astype("f4")
        model.save_model(str(WORK / f"random-{arm}.txt"))
    sc = {}
    co = {}
    for typ, heads, mask in [
        ("production", source_scores, ok),
        ("random", logits, calib),
    ]:
        for arm in ARMS:
            sc[f"{typ}_{arm}"], co[f"{typ}_{arm}"] = combine(
                b.astype(float), [heads[arm]], y, mask, ff
            )
        for arm, ctrl in [("common", "raw"), ("true", "common"), ("placebo", "common")]:
            name = f"{typ}_{arm}_minus_{ctrl}"
            sc[name], co[name] = combine(
                b.astype(float), [heads[arm].astype(float) - heads[ctrl]], y, mask, ff
            )
    waves = measure(d, b, sc)
    for name, mask in [
        ("early", (t > FIT_END) & (t <= TUNE_END)),
        ("late", t > TUNE_END),
    ]:
        p = pairs(d, mask, 4419)
        winners, rivals, mass = p[:3]
        rr = waves[name]
        for typ, heads in [("production", source_scores), ("random", logits)]:
            pairscores[f"{name}_{typ}"] = {
                arm: judge(
                    (v if typ == "production" else b + v)[winners]
                    - (v if typ == "production" else b + v)[rivals],
                    mass,
                )
                for arm, v in heads.items()
            }
            for arm, ctrl in [
                ("true", "common"),
                ("true", "placebo"),
                ("common", "raw"),
            ]:
                for sel in ["native", "blended", "isolated"]:
                    if sel == "isolated" and (arm == "common" or ctrl == "common"):
                        continue
                    if sel == "native":
                        a, g = (
                            heads[z] if typ == "production" else b + heads[z]
                            for z in [arm, ctrl]
                        )
                    elif sel == "blended":
                        a, g = (sc[f"{typ}_{z}"] for z in [arm, ctrl])
                    else:
                        a, g = (sc[f"{typ}_{z}_minus_common"] for z in [arm, ctrl])
                    sub = [v[mask] for v in (ff, i, y)]
                    w1, k1 = ranked_metrics(a[mask], *sub)
                    w0, k0 = ranked_metrics(g[mask], *sub)
                    yy = y[mask]
                    rr[f"{typ}_{sel}_{arm}_vs_{ctrl}"] = dict(
                        delta=float((w1 - w0).mean()),
                        first_fixed=int(np.sum((yy[k1] > 0) & (yy[k0] == 0))),
                        first_lost=int(np.sum((yy[k1] == 0) & (yy[k0] > 0))),
                    )
    write(
        HERE / "results.json",
        dict(
            waves=waves,
            coefficients=co,
            ordinary_held=source_check,
            ordinary_rows=len(src),
            sampled_random_fit=warm[0].size,
            calibration_feeds=int(calib[st].sum()),
            official_pairs=pairscores,
        ),
    )
    print(
        {
            w: {
                k: r["scores"][k]["delta"]
                for k in [
                    "production_common_minus_raw",
                    "production_true_minus_common",
                    "production_placebo_minus_common",
                    "random_true_minus_common",
                    "random_placebo_minus_common",
                ]
            }
            for w, r in waves.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
