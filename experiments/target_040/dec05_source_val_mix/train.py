"""Fixed-recipe LambdaMART on chronological val slates and equal-weight exploration train slates."""

import gc
import json
import numpy as np
import lightgbm as lgb
from avito_ranker.data.flatten import read_feeds, read_flat, rows_of_feeds
from ..dec04_exposure import fit
from ..dec04_bounded_features.covis import OUT as CV, NAMES
from ..dec05_gradient.select import buyer_fold
from ..fdx_pilot.adapt import temporal_split
from ..fdx_pilot.train import training_indices, write_array
from ..dec05_e125_packed.panel import digest, json_out

OUT = fit.OUT.parent / "dec05_source_val_mix"
CACHE = (
    fit.OUT.parent / "dec04_shift/train",
    fit.OUT / "train",
    fit.OUT / "global-panel/train",
)
SEED = 512131
ARMS = ("val", "random", "ordered")
PARAMS = dict(
    objective="lambdarank",
    label_gain=[0, 1],
    lambdarank_truncation_level=80,
    num_leaves=23,
    min_data_in_leaf=200,
    learning_rate=0.055,
    max_bin=63,
    feature_fraction=1.0,
    lambda_l2=5.0,
    num_threads=2,
    force_col_wise=True,
    verbosity=-1,
    seed=SEED,
    deterministic=True,
)
ROUNDS = 112


def info(f):
    return json.loads((f / "info.json").read_text())


def covis(split, ids, n):
    with np.load(CV / f"{split}-roster.npz") as zz:
        i = np.searchsorted(zz["ids"], ids)
        np.testing.assert_array_equal(zz["ids"][i], ids)
        lo = zz["off"][i]
        np.testing.assert_array_equal(zz["off"][i + 1] - lo, n)
    raw = np.load(CV / f"{split}.npy", mmap_mode="r")
    return np.log1p(raw[rows_of_feeds(lo, n)])


def source():
    tab = read_feeds("train")
    with np.load(fit.OUT.parent / "dec04_shift/density.npz") as d:
        ids, p = d["ids"], d["prandom"]
    stores = []
    for root in CACHE:
        with np.load(root / "roster.npz") as r:
            stores.append((r["ids"], r["starts"]))
    ids_cache = np.unique(np.concatenate([s[0] for s in stores]))
    size = tab["M"].to_numpy()
    eligible = np.isin(ids, ids_cache) & (size[ids] >= 50)
    random = ids[eligible & (p >= 0.90)]
    ordered_pool = ids[eligible & (p <= 0.10)]
    # One reproducible production-order placebo per randomized feed. Match raw slate length in 10-candidate bins.
    rng = np.random.default_rng(SEED)
    sg = size[random] // 10
    og = size[ordered_pool] // 10
    counts = {k: min(int((sg == k).sum()), int((og == k).sum())) for k in np.unique(sg)}
    ordered = np.sort(
        np.concatenate(
            [rng.choice(ordered_pool[og == k], v, False) for k, v in counts.items()]
        )
    )
    random = np.sort(
        np.concatenate(
            [rng.choice(random[sg == k], v, False) for k, v in counts.items()]
        )
    )
    choices = dict(random=random, ordered=ordered)
    allowed = training_indices(len(tab), 630242, 20261202)[:630241]
    uu = np.concatenate([read_feeds(s)["user_id"].to_numpy() for s in ("val", "test")])
    rec = {}
    arrays = {}
    for arm, chosen in choices.items():
        n = size[chosen].astype("i8")
        o = n.cumsum() - n
        users = tab["user_id"].to_numpy()[chosen]
        isfuture = np.isin(users, uu[uu > 0])
        if isfuture.any() or not np.isin(chosen, allowed).all():
            raise ValueError("Non-eligible source buyer or slate")
        names = info(CACHE[0])
        features = np.empty((n.sum(), len(names["features"])), "f4")
        used = np.zeros(len(chosen), bool)
        for root, (rids, off) in zip(CACHE, stores, strict=True):
            take = np.flatnonzero(~used & np.isin(chosen, rids))
            if not len(take):
                continue
            si = np.searchsorted(rids, chosen[take])
            nn = n[take]
            np.testing.assert_array_equal(off[si + 1] - off[si], nn)
            if info(root)["features"] != names["features"]:
                raise ValueError("Source feature names differ")
            raw = np.load(root / "x.npy", mmap_mode="r")
            src = rows_of_feeds(off[si], nn)
            dst = rows_of_feeds(o[take], nn)
            features[dst] = fit.prepare_x(raw, names, src)
            used[take] = True
        if not used.all():
            raise ValueError("Missing source vectors")
        if not np.all(np.diff(tab["timestamp"].to_numpy()[chosen]) >= 0):
            raise ValueError("Non-chronological source")
        rows = rows_of_feeds(tab["cand_off"].to_numpy()[chosen], n)
        y = read_flat("train", "cand_target")[rows]
        pp = p[np.searchsorted(ids, chosen)]
        arrays[arm] = (np.column_stack([features, covis("train", chosen, n)]), y, n)
        rec[arm] = dict(
            feeds=len(chosen),
            rows=int(n.sum()),
            clicks=int(y.sum()),
            known_eval_buyer_overlap=int(isfuture.sum()),
            fidx_sha256=digest(chosen.astype("<i8")),
            probability_quantiles=np.quantile(pp, [0, 0.25, 0.5, 0.75, 1]).tolist(),
            length_quantiles=np.quantile(n, [0, 0.25, 0.5, 0.75, 1]).tolist(),
            max_timestamp=int(tab["timestamp"].to_numpy()[chosen].max()),
        )
        write_array(OUT / f"{arm}-fidx.npy", chosen)
    return arrays, rec, names["features"] + list(NAMES)


def evaluation_x(s):
    f = read_feeds(s)
    n = f["M"].to_numpy().astype("i8")
    out = fit.OUT / s
    with np.load(out / "roster.npz") as rr:
        np.testing.assert_array_equal(rr["ids"], np.arange(len(n)))
    xx = np.load(out / "x.npy", mmap_mode="r")
    return np.column_stack(
        [fit.prepare_x(xx, info(out)), covis(s, np.arange(len(n)), n)]
    )


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    arrays, source_rec, names = source()
    meta, fit_ids, waves = temporal_split()
    n = meta["M"].to_numpy().astype("i8")
    o = n.cumsum() - n
    uid, feed = meta["user_id"].to_numpy(), meta["feed_id"].to_numpy()
    bkey = np.where(uid > 0, uid, -1 - feed.astype("i8"))
    folds = buyer_fold(uid, feed, 2)
    if max(v["max_timestamp"] for v in source_rec.values()) >= meta["timestamp"].min():
        raise ValueError("Source timestamp crosses target")
    vx = evaluation_x("val")
    y = read_flat("val", "cand_target")
    json_out(
        OUT / "protocol.json",
        dict(
            params=PARAMS,
            trees=ROUNDS,
            features=names,
            source=source_rec,
            early_source_val=len(fit_ids),
            total_distinct_train=len(arrays["ordered"][2]) + len(arrays["random"][2]),
            sampling="Prandom >= 0.90 and length >= 50, cached source slates in common support with length-matched placebo. Placebo prandom <= .10 matched in ten-candidate bins. Source and val weight 1 per candidate, native LambdaRank query normalization.",
        ),
    )
    for arm in ARMS:
        area = OUT / arm
        area.mkdir(exist_ok=True)
        for excluded in (-1, 0, 1):
            tag = "forward" if excluded == -1 else f"fold{excluded}"
            if (area / f"{tag}-val.npy").is_file():
                continue
            trainids = (
                fit_ids if excluded == -1 else fit_ids[folds[fit_ids] != excluded]
            )
            evalu = (
                np.arange(len(n))
                if excluded == -1
                else fit_ids[folds[fit_ids] == excluded]
            )
            if excluded >= 0 and np.intersect1d(bkey[evalu], bkey[trainids]).size:
                raise ValueError("OOF buyer overlap")
            ix = rows_of_feeds(o[trainids], n[trainids])
            x, yy, sz = vx[ix], y[ix], n[trainids]
            if arm != "val":
                sx, sy, sn = arrays[arm]
                # Maintain the same source-to-target ratio in both OOF folds and forward training.
                count = round(len(sn) * len(trainids) / len(fit_ids))
                rng = np.random.default_rng(SEED + max(0, excluded))
                keep = np.sort(rng.choice(len(sn), count, replace=False))
                sr = rows_of_feeds((sn.cumsum() - sn)[keep], sn[keep])
                x = np.concatenate([x, sx[sr]])
                yy = np.r_[yy, sy[sr]]
                sz = np.r_[sz, sn[keep]]
            model = lgb.train(
                PARAMS,
                lgb.Dataset(x, label=yy, group=sz, feature_name=names),
                num_boost_round=ROUNDS,
            )
            model.save_model(area / f"{tag}.lgb")
            ix = rows_of_feeds(o[evalu], n[evalu])
            pp = model.predict(vx[ix], num_threads=2).astype("f4")
            write_array(area / f"{tag}-val.npy", pp)
            print(arm, tag, len(trainids), len(sz), len(yy), flush=True)
            del x, yy, sz, model
            gc.collect()
        forward = np.load(area / "forward-val.npy")
        oof = forward.copy()
        for k in range(2):
            sub = fit_ids[folds[fit_ids] == k]
            oof[rows_of_feeds(o[sub], n[sub])] = np.load(area / f"fold{k}-val.npy")
        if not np.isfinite(oof).all():
            raise ValueError("Missing OOF")
        write_array(area / "oof-val.npy", oof)
    del vx, arrays
    gc.collect()
    tx = evaluation_x("test")
    for arm in ARMS:
        area = OUT / arm
        if not (area / "test.npy").exists():
            write_array(
                area / "test.npy",
                lgb.Booster(model_file=str(area / "forward.lgb"))
                .predict(tx, num_threads=2)
                .astype("f4"),
            )


if __name__ == "__main__":
    run()
