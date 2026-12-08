"""Map new per-feed rank ensembles into the same calibrated, confirmed production score."""

import json
import numpy as np
import polars as pl
from .data import ARMS, HERE, WORK, write
from ..organic_choices.evaluate import baselines, CHOICE
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import apply, HERE as COV, depths
from ..choice_expert.evaluate import (
    FIT_END,
    TUNE_END,
    R02,
    components,
    centered,
    ranked_metrics,
    official_scorer,
    transfer,
    BINS,
)
from experiments.neural_fulltrain_20261117.compare import ordinal

KEY = ["feed_id", "item_id"]


def order(f, i, branches):
    return ordinal(f, i, np.mean([ordinal(f, i, s) for s in branches], axis=0))


def mapped(f, i, rank, distribution):
    src = np.lexsort((i, distribution, f))
    dst = np.lexsort((i, rank, f))
    st, n = components(f)
    v = distribution[src].astype("f8") + 1e-10 * (np.arange(len(f)) - np.repeat(st, n))
    out = np.empty_like(v)
    out[dst] = v
    return centered(out, st, n)


def comb(anchor, prior_personal, w, feed, old, new, cw):
    choice = (w["base"] * anchor + w["expert"] * prior_personal / w["scale"]).astype(
        "f4"
    )
    return apply(choice, old, new, feed, cw)


def experiment(f, i, b, anchor, personal, w, old, recent, cw, archive, trained):
    distribution = np.mean(
        [archive[seed].astype("f8") for seed in [666, 42, 2026]], axis=0
    )
    archive_order = order(f, i, [archive[seed] for seed in [666, 42, 2026]])
    baseline_map = mapped(f, i, archive_order, distribution)
    scores = {"current": b, "r02": archive_order}
    maps = {}
    for arm, perseed in trained.items():
        a = order(f, i, [perseed[666], perseed[42], archive[2026]])
        scores["stand_" + arm] = a
        amap = mapped(f, i, a, distribution)
        maps[arm] = amap
        scores[arm] = comb(
            anchor + (amap - baseline_map), personal, w, f, old, recent, cw
        )
        scores["replace_all_" + arm] = comb(amap, personal, w, f, old, recent, cw)
    for comp in ["old", "random"]:
        scores["new_minus_" + comp] = comb(
            anchor + (maps["new"] - maps[comp]), personal, w, f, old, recent, cw
        )
    return scores


def frozen_context(key_file):
    raw, _, anchor, models, release = baselines()
    keys, old, recent = arrays("val")
    assert keys.cast(raw.select(KEY).schema).equals(raw.select(KEY))
    had = raw["timestamp"].to_numpy() > FIT_END
    ff = raw["feed_id"].to_numpy()[had]
    ii = raw["item_id"].to_numpy()[had]
    rr = raw.filter(pl.Series(had))
    assert (
        pl.read_parquet(key_file)
        .cast(rr.select(*KEY, "target").schema)
        .equals(rr.select(*KEY, "target"))
    )
    arc = {}
    for seed in [666, 42, 2026]:
        p = pl.read_parquet(R02 / f"seed-{seed}/validation_predictions.parquet").sort(
            KEY
        )
        assert (
            p.select(*KEY, "target")
            .cast(rr.select(*KEY, "target").schema)
            .equals(rr.select(*KEY, "target"))
        )
        arc[seed] = p["score"].to_numpy()
    personal = pl.read_parquet(CHOICE / "validation-predictions-equal-42-666.parquet")
    assert (
        personal.select(*KEY, "target")
        .cast(raw.select(*KEY, "target").schema)
        .equals(raw.select(*KEY, "target"))
    )
    st, n = components(ff)
    personal = centered(
        personal["direct"].to_numpy()[had].astype("f8")
        - personal["intrinsic"].to_numpy()[had].astype("f8"),
        st,
        n,
    )
    w = release["weights"]["personal_vs_intrinsic"]
    cw = json.loads((COV / "submission.json").read_text())["calibration"]
    old, recent = old[had], recent[had]
    baseline = apply(models["choice_release"][had], old, recent, ff, cw)
    np.testing.assert_array_equal(
        comb(anchor[had], personal, w, ff, old, recent, cw), baseline
    )
    return rr, (ff, ii, baseline, anchor[had], personal, w, old, recent, cw, arc)


def official_raw(active=(42, 666)):
    rr, context = frozen_context(WORK / "keys.parquet")
    arc = context[-1]
    branches = {
        a: {
            s: np.load(WORK / f"{a}-{s}.npy") if s in active else arc[s]
            for s in (42, 666)
        }
        for a in ARMS
    }
    return rr, experiment(*context, branches)


def evaluate(active=(42, 666)):
    d, pred = official_raw(active)
    f, t, i, y = [
        d[k].to_numpy() for k in ["feed_id", "timestamp", "item_id", "target"]
    ]
    judge = official_scorer()
    bins = json.loads(BINS.read_text())["bins"]
    res = {}
    for name, sel in [("early", t <= TUNE_END), ("late", t > TUNE_END)]:
        ff, ii, yy = [x[sel] for x in (f, i, y)]
        _, sz = components(ff)
        values = {}
        for key, arr in pred.items():
            s = arr[sel].astype("f4")
            nd, top = ranked_metrics(s, ff, ii, yy)
            values[key] = nd, top
            nd0 = judge(pl.DataFrame(dict(feed_id=ff, target=yy, score=s)))["ndcg"]
            np.testing.assert_allclose(nd.mean(), nd0, atol=1e-12, rtol=0)
        nd0, top0 = values["current"]
        base_rank = depths(pred["current"][sel], ff, ii, yy)
        comp = {}
        for k, (nd, top) in values.items():
            diff = nd - nd0
            rank = depths(pred[k][sel], ff, ii, yy)
            comp[k] = dict(
                full=float(nd.mean()),
                to_current=float(diff.mean()),
                public_length_weighted=transfer(diff, sz, bins),
                to_old=float((nd - values["old"][0]).mean()),
                to_random=float((nd - values["random"][0]).mean()),
                first_fixed=int(((yy[top] > 0) & (yy[top0] == 0)).sum()),
                first_lost=int(((yy[top] == 0) & (yy[top0] > 0)).sum()),
                improved=int((diff > 1e-12).sum()),
                worsened=int((diff < -1e-12).sum()),
                deep_to_top10=int(((base_rank > 30) & (rank <= 10) & (yy > 0)).sum()),
                top10_to_deep=int(((base_rank <= 10) & (rank > 30) & (yy > 0)).sum()),
                lengths={
                    z: float(diff[ok].mean())
                    for z, ok in [
                        ("short", sz <= 50),
                        ("mid", (sz > 50) & (sz < 120)),
                        ("long", sz >= 120),
                    ]
                },
            )
        own = values["new"]
        to = {}
        for other in ["old", "random", "current"]:
            base, bt = values[other]
            diff = own[0] - base
            to[other] = dict(
                delta=float(diff.mean()),
                first_fixed=int(((yy[own[1]] > 0) & (yy[bt] == 0)).sum()),
                first_lost=int(((yy[own[1]] == 0) & (yy[bt] > 0)).sum()),
                public_length_weighted=transfer(diff, sz, bins),
            )
        res[name] = dict(
            feeds=len(sz),
            candidates=len(ff),
            positive_rows=int(yy.sum()),
            arms=comp,
            new_to=to,
            oracle_adapted_plus_base=float(
                (
                    np.maximum.reduce(
                        [values[k][0] for k in ["new", "old", "random", "current"]]
                    )
                    - nd0
                ).mean()
            ),
        )
    dest = "results.json" if len(active) == 2 else f"seed-{active[0]}-results.json"
    write(HERE / dest, res)
    print({k: w["new_to"] for k, w in res.items()}, flush=True)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("--seed", type=int, choices=[42, 666])
    args = cli.parse_args()
    evaluate((args.seed,) if args.seed else (42, 666))
