"""Measure disappearance of a listing's real earlier rivals conditional on its own supply and choices."""

import json
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit
from .build import HERE, WORK
from ..cross_category_audience.evaluate import combine
from ..all_shards_boost.evaluate import raw_inputs
from ..choice_expert.evaluate import (
    components,
    ranked_metrics,
    official_scorer,
    FIT_END,
    TUNE_END,
)
from ..exact_covisits.recent.release import depths

NAMES = [
    "own_old",
    "own_new",
    "own_fade",
    "prior_lost",
    "prior_won",
    "past_balance",
    "rival_prior_count",
    "rival_recent_visibility",
    "all_rivals_fade",
]
EXTRA = [
    "past_winner_decline",
    "past_loser_decline",
    "past_winner_quiet",
    "past_loser_quiet",
    "own_active_winner_decline",
]


def bank(pair, ct, traffic, end, latest, idx):
    ids = np.unique(
        np.r_[pair["wi"][pair["day"] <= end], pair["li"][pair["day"] <= end]]
    )
    mapping = np.full(len(ct), -1, "i4")
    mapping[ids] = np.arange(len(ids), dtype="i4")
    q = np.nonzero(pair["day"] <= end)[0]
    wi = mapping[pair["wi"][q]]
    li = mapping[pair["li"][q]]
    sim = pair["sim"][q]
    binning = np.minimum(1, (sim - 0.55) / 0.45) * 0.55 + 0.45
    weight = binning / (1 + abs(pair["wp"][q] - pair["lp"][q]) / 8)
    old = ct[ids, : end + 1].sum(1).astype("f4")
    new = ct[ids, end + 1 : latest + 1].sum(1).astype("f4")
    tail = ct[ids, max(0, end - 2) : end + 1].sum(1)
    tr = traffic[end + 1 : latest + 1].sum() / traffic[: end + 1].sum()
    expected = old * tr
    fade = np.log((expected + 2) / (new + 2)).clip(-3, 3)
    quiet = (expected >= 1) & (new == 0)
    # Permute complete future visibility histories across distinct former rivals, matching known past supply.
    category = np.zeros(len(ids), "i4")
    category[wi] = pair["cat"][q]
    category[li] = pair["cat"][q]
    size = np.digitize(old, [2, 3, 4, 6, 9, 15, 25, 50, 100, 250])
    trend = np.digitize(tail / old.clip(1), [0.1, 0.35, 0.65, 0.9])
    gp = (category * 12 + size) * 6 + trend
    rng = np.random.default_rng(18591 + end)
    sorted_ids = np.argsort(gp, kind="stable")
    shuf = sorted_ids[np.lexsort((rng.random(len(ids)), gp[sorted_ids]))]
    perm = np.empty_like(shuf)
    perm[sorted_ids] = shuf
    assert np.array_equal(gp[perm], gp)
    n = len(ids)

    def spread(focal, rival, x):
        return np.bincount(focal, weights=weight * x[rival], minlength=n)

    lose = spread(li, wi, np.ones(n))
    win = spread(wi, li, np.ones(n))
    denom = lose + win + 2

    def total(x):
        return (spread(li, wi, x) + spread(wi, li, x)) / denom

    suf = old / (old + 4)

    def remaining(pa):
        fl = fade[pa] * suf
        qu = quiet[pa] * suf
        defeat = spread(li, wi, fl) / (2 + lose)
        victory = spread(wi, li, fl) / (2 + win)
        a = spread(li, wi, qu)
        b = spread(wi, li, qu)
        return np.column_stack(
            (defeat, victory, a / (2 + lose), b / (2 + win), defeat * (new > 0))
        ).astype("f4"), (a > 0) & (new > 0)

    data = np.column_stack(
        (
            np.log1p(old),
            np.log1p(new),
            fade,
            np.log1p(lose),
            np.log1p(win),
            (win - lose) / denom,
            total(np.log1p(old)),
            total((new > 0) * suf),
            total(fade * suf),
        )
    ).astype("f4")
    real, sensitive = remaining(np.arange(n))
    sham, _ = remaining(perm)
    query = mapping[idx]
    ok = query >= 0

    def take(x):
        out = np.zeros((len(query), x.shape[1]), "f4")
        out[ok] = x[query[ok]]
        return out

    outr = np.zeros(len(query), "?")
    outr[ok] = sensitive[query[ok]]
    return dict(
        common=take(data), real=take(real), sham=take(sham), eligible=ok, sensitive=outr
    ), dict(
        recent_from=int(end + 1),
        recent_through=int(latest),
        older_pairs=len(q),
        old_ids=n,
        fade_shuffled=float(np.mean(fade != fade[perm])),
        focal_with_activity_after_a_rival_fell_quiet=int(sensitive.sum()),
        old_opponents_later_quiet=int(quiet.sum()),
    )


def pairdata(pair, ct, traffic, end, latest, hold):
    test = np.flatnonzero(np.isin(pair["day"], hold))
    idx = np.r_[pair["wi"][test], pair["li"][test]]
    ctx, inventory = bank(pair, ct, traffic, end, latest, idx)
    n = len(test)
    doc = pair["doc"][test]
    w = 1 / np.bincount(doc)[doc]
    w /= w.sum()
    agep = np.column_stack(
        (
            np.log1p(pair["wp"][test]) - np.log1p(pair["lp"][test]),
            (pair["wp"][test] - pair["lp"][test]) / 8,
        )
    )
    both = np.column_stack((ctx["eligible"][:n], ctx["eligible"][n:]))
    return (
        {
            k: np.column_stack((agep, a[:n] - a[n:])).astype("f4")
            if k == "common"
            else a[:n] - a[n:]
            for k, a in ctx.items()
            if k in ("common", "real", "sham")
        },
        w,
        both,
        inventory,
    )


def fit(x, w):
    norm = np.sqrt(np.average(x * x, axis=0, weights=w)).clip(0.03)
    xx = np.ascontiguousarray(x / norm, dtype="f4")
    weight = w.astype("f4")

    def loss(v):
        z = xx @ v.astype("f4")
        v = v.astype("f8")
        return float(
            np.average(np.logaddexp(0.0, -z), weights=w) + 0.025 * np.dot(v, v)
        ), (-(xx.T @ (weight * expit(-z)))).astype("f8") + 0.05 * v

    r = minimize(loss, np.zeros(xx.shape[1]), jac=True, method="L-BFGS-B")
    assert r.success
    return r.x / norm


def main():
    ids = np.load(WORK / "ids.npy")
    ct = np.load(WORK / "count.npy", mmap_mode="r")
    traffic = np.load(WORK / "volume.npy")
    p = pl.read_parquet(WORK / "pairs.parquet")
    pair = {k: p[k].to_numpy() for k in ("wp", "lp", "sim", "doc", "day")}
    pair["cat"] = p["category_id"].to_numpy()
    pair["wi"] = np.searchsorted(ids, p["winner"].to_numpy()).astype("i4")
    pair["li"] = np.searchsorted(ids, p["loser"].to_numpy()).astype("i4")
    tr, w, _, report1 = pairdata(pair, ct, traffic, 3, 5, [6, 7])
    held, v, both, report2 = pairdata(pair, ct, traffic, 7, 9, [12, 13, 14])
    weights = {}
    source = {}
    for a in ("common", "real", "sham"):
        X = tr["common"] if a == "common" else np.column_stack((tr["common"], tr[a]))
        xt = (
            held["common"]
            if a == "common"
            else np.column_stack((held["common"], held[a]))
        )
        ww = fit(X, w)
        z = xt @ ww
        weights[a] = ww
        source[a] = {}
        for tag, m in [
            ("all", np.ones(len(z), "?")),
            ("one_eligible", both.any(1)),
            ("both_eligible", both.all(1)),
        ]:
            source[a][tag] = dict(
                pairs=int(m.sum()),
                correct=float(np.average((z[m] > 0) + 0.5 * (z[m] == 0), weights=v[m])),
                logloss=float(np.average(np.logaddexp(0, -z[m]), weights=v[m])),
            )
    raw, fitmask, base, _ = raw_inputs()
    ff, ii, tt, yy = [
        raw[k].to_numpy() for k in ("feed_id", "item_id", "timestamp", "target")
    ]
    ix = np.searchsorted(ids, ii)
    assert np.array_equal(ids[ix], ii)
    ctx, report3 = bank(pair, ct, traffic, 9, 14, ix)
    scores = {"base": base}
    cal = {}
    g = ["common", "real", "sham"]
    analytic = {}
    for k in g:
        features = (
            ctx["common"] if k == "common" else np.column_stack((ctx["common"], ctx[k]))
        )
        value = (
            features @ weights[k][2:]
        )  # Historical position offsets never enter ranking on the official waves.
        analytic[k] = value
    for k, terms in [
        ("common", [analytic["common"]]),
        ("primary", [analytic["real"] - analytic["common"]]),
        ("sham", [analytic["sham"] - analytic["common"]]),
        ("contrast", [analytic["real"] - analytic["sham"]]),
        ("direct", [ctx["real"][:, 0]]),
        ("direct_sham", [ctx["sham"][:, 0]]),
    ]:
        scores[k], cal[k] = combine(base.astype("f8"), terms, yy, fitmask, ff)
    judge = official_scorer()
    out = {}
    for name, m in [
        ("early", (tt > FIT_END) & (tt <= TUNE_END)),
        ("late", tt > TUNE_END),
    ]:
        f, i, y, b = ff[m], ii[m], yy[m], base[m]
        nd, top = ranked_metrics(b, f, i, y)
        rd = depths(b, f, i, y)
        eligible = ctx["eligible"][m]
        sensitive = ctx["sensitive"][m]
        res = {}
        for k, a in scores.items():
            s = a[m]
            v, t = ranked_metrics(s, f, i, y)
            r = depths(s, f, i, y)
            d = v - nd
            score = judge(pl.DataFrame(dict(feed_id=f, target=y, score=s)))["ndcg"]
            np.testing.assert_allclose(v.mean(), score, atol=1e-12, rtol=0)
            res[k] = dict(
                ndcg=score,
                delta=float(d.mean()),
                perfect_feed_switch=float(np.maximum(0, d).mean()),
                fixed=int((y[t] > y[top]).sum()),
                lost=int((y[t] < y[top]).sum()),
                deep_to_top10=int(((y > 0) & (rd > 30) & (r <= 10)).sum()),
                top10_to_deep=int(((y > 0) & (rd <= 10) & (r > 30)).sum()),
            )
        cover = {}
        for k, inc in [
            ("any_rival", eligible),
            ("former_winner_quiet_own_still_seen", sensitive),
        ]:
            oracle = b.astype("f8") + np.where(y > 0, 500.0, -500.0) * inc
            en, _ = ranked_metrics(oracle, f, i, y)
            cover[k] = dict(
                rows=int(inc.sum()),
                positives=int(y[inc].sum()),
                deep_positives=int(((y > 0) & inc & (rd > 30)).sum()),
                oracle_delta=float((en - nd).mean()),
            )
        out[name] = dict(feeds=len(top), coverage=cover, scores=res)
    receipt = dict(
        source_train_pairs=len(w),
        source_hold_pairs=len(both),
        source=source,
        banks=[report1, report2, report3],
        columns=NAMES + EXTRA,
        calibration=cal,
        waves=out,
    )
    (HERE / "results.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )
    print("source", source, flush=True)
    print(
        [
            (k, z["coverage"], z["scores"]["primary"], z["scores"]["sham"])
            for k, z in out.items()
        ],
        flush=True,
    )


if __name__ == "__main__":
    main()
