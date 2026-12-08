"""One fixed early target adaptation recipe for the two independent global source arms."""

import gc
import json
from pathlib import Path
import numpy as np
import lightgbm as lgb
from avito_ranker.data.flatten import rows_of_feeds
from avito_ranker.metrics import ndcg_per_feed
from ..dec04_exposure import fit
from ..dec04_stack import scores
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_gradient.select import buyer_fold
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from ..fdx_pilot.adapt import temporal_split
from ..fdx_pilot.train import write_array
from .panel import ARMS, OUT, STORE
from .train import CONFIG, ROUNDS

DEST = OUT / "target"
VARIANTS = ("val", *ARMS)


def source_inputs(arm, part):
    if arm == "val":
        return None
    ids = np.load(OUT / f"{arm}{'-8k' if part else ''}-fidx.npy")
    with np.load(STORE / "train/roster.npz") as rr:
        indices = rr["ids"]
        g = np.searchsorted(indices, ids)
        np.testing.assert_array_equal(indices[g], ids)
        starts = rr["starts"]
        n = np.diff(starts)[g]
        rows = rows_of_feeds(starts[g], n)
        labels = rr["labels"][rows]
        pos = rr["positions"][rows]
    exposure = json.loads((OUT / "offset.json").read_text())["exposure"]
    click, count = np.array(exposure["click"]), np.array(exposure["count"])
    prior = (click.sum(0) + 3) / (count.sum(0) + 100)
    prob = np.clip((click + 100 * prior) / (count + 100), 0.0001, 0.9999)
    offset = np.log(prob / (1 - prob))[
        np.repeat(np.digitize(n, fit.SIZE_BINS), n), np.digitize(pos, fit.POS_BINS)
    ]
    sx = np.load(STORE / "train/x.npy", mmap_mode="r")
    info = json.loads((STORE / "train/info.json").read_text())
    return fit.prepare_x(sx, info, rows), labels, n, offset


def main():
    DEST.mkdir(exist_ok=True)
    table, fitids, waves = temporal_split()
    size = table["M"].to_numpy().astype("i8")
    off = size.cumsum() - size
    uid, feed = table["user_id"].to_numpy(), table["feed_id"].to_numpy()
    keys = np.where(uid > 0, uid, -1 - feed.astype("i8"))
    fold = buyer_fold(uid, feed, 2)
    assert (
        len(fitids) == 7492
        and not np.isin(keys[fitids], keys[waves["early"] | waves["late"]]).any()
    )
    train_recs = {}
    path = fit.OUT / "val"
    info = json.loads((path / "info.json").read_text())
    vx = fit.prepare_x(np.load(path / "x.npy", mmap_mode="r"), info)
    with np.load(path / "roster.npz") as rr:
        y = rr["labels"]
        np.testing.assert_array_equal(rr["ids"], np.arange(len(size)))
        np.testing.assert_array_equal(rr["starts"][:-1], off)
    for arm in VARIANTS:
        dest = DEST / arm
        dest.mkdir(exist_ok=True)
        for tag in ("forward", "fold0", "fold1"):
            part = tag != "forward"
            train = fitids[fold[fitids] != int(tag[-1])] if part else fitids
            test = (
                fitids[fold[fitids] == int(tag[-1])] if part else np.arange(len(size))
            )
            if part:
                assert len(np.intersect1d(keys[train], keys[test])) == 0
            train_recs[tag] = dict(
                fit=len(train),
                target_fit_sha256=digest(train),
                known_buyer_overlap_with_late=0,
                oof_eval=len(test) if part else None,
            )
            if (dest / f"{tag}-val.npy").is_file():
                continue
            tr = rows_of_feeds(off[train], size[train])
            xx, yy, n = vx[tr], y[tr], size[train]
            init = np.zeros(len(yy), "f4")
            if arm != "val":
                sx, sy, sn, sb = source_inputs(arm, part)
                xx = np.concatenate([xx, sx])
                yy = np.r_[yy, sy]
                n = np.r_[n, sn]
                init = np.r_[init, sb]
                del sx, sy, sn, sb
            ds = lgb.Dataset(
                xx, label=yy, group=n, feature_name=info["features"], init_score=init
            )
            print("target", arm, tag, len(train), len(n), len(yy), flush=True)
            model = lgb.train(CONFIG, ds, num_boost_round=ROUNDS)
            model.save_model(dest / f"{tag}.lgb")
            testrows = rows_of_feeds(off[test], size[test]) if part else slice(None)
            val = model.predict(vx[testrows], num_threads=2).astype("f4")
            write_array(dest / f"{tag}-val.npy", val)
            del xx, yy, n, ds, model
            gc.collect()
        pred = np.load(dest / "forward-val.npy").copy()
        for k in (0, 1):
            test = fitids[fold[fitids] == k]
            pred[rows_of_feeds(off[test], size[test])] = np.load(
                dest / f"fold{k}-val.npy"
            )
        assert np.isfinite(pred).all()
        write_array(dest / "oof-val.npy", pred)
    del vx
    gc.collect()
    val, g, labels, test, tekeys, masks, clean = split_data()
    np.testing.assert_array_equal(labels["target"].to_numpy(), y)
    rep = dict(
        models={},
        paired={},
        target_folds=train_recs,
        source_fidx="full 16384-source roster for forward; its fixed nested 8192 in each restricted target fit fold",
        evaluation="All = buyer OOF for each of the 7492 eligible fit-slate rows, single earlier fit for all remaining rows. Late = forward predictions only.",
    )
    per = {}
    for arm in VARIANTS:
        o = np.load(DEST / arm / "oof-val.npy")
        f = np.load(DEST / arm / "forward-val.npy")
        s1, sig = scores.official_report(labels, o, val, g, {"all": masks["all"]})
        s2, _ = scores.official_report(
            labels, f, val, g, {"late": masks["late"], "early_disjoint": clean}
        )
        rep["models"][arm] = {**s1, **s2}
        rep["organizer"] = sig
        by = [ndcg_per_feed(z, y, off, size) for z in (o, f)]
        np.testing.assert_allclose(
            [by[0].mean(), by[1][masks["late"]].mean(), by[1][clean].mean()],
            [s1["all"], s2["late"], s2["early_disjoint"]],
            rtol=0,
            atol=2e-10,
        )
        per[arm] = by
    for arm in ARMS:
        b = ndcg_per_feed(np.load(OUT / f"{arm}-val.npy"), y, off, size)
        per[f"{arm}_source"] = [b, b]
    for a, b in (
        ("adapted", "uniform"),
        ("adapted", "val"),
        ("uniform", "val"),
        ("adapted", "adapted_source"),
        ("uniform", "uniform_source"),
    ):
        rep["paired"][a + "_minus_" + b] = {
            k: blend.pair(
                per[a][i][masks[k]], per[b][i][masks[k]], uid[masks[k]], feed[masks[k]]
            )
            for k, i in (("all", 0), ("late", 1))
        }
    chosen = max(VARIANTS, key=lambda a: rep["models"][a]["early_disjoint"])
    rep["chosen"] = chosen
    path = fit.OUT / "test"
    tx = fit.prepare_x(np.load(path / "x.npy", mmap_mode="r"), info)
    score = (
        lgb.Booster(model_file=str(DEST / chosen / "forward.lgb"))
        .predict(tx, num_threads=2)
        .astype("f4")
    )
    write_array(DEST / chosen / "test.npy", score)
    rep["submission"] = blend.serialize_submission(
        DEST / "target-global-submission.parquet", score, tekeys, blend.TEMPLATE
    )
    for p in (DEST / "results.json", Path(__file__).with_name("target.json")):
        json_out(p, rep)
    print(rep["models"], rep["chosen"], rep["submission"], flush=True)


if __name__ == "__main__":
    main()
