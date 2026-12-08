"""Predict observed compatibility with random order from previous traffic without using the current order."""

import json
import numpy as np
import polars as pl
import lightgbm as lgb
from scipy.special import logit, expit
from scipy.optimize import minimize
from scipy.stats import rankdata
from .stage import HERE, WORK

FIT = 1789257600
LATE = 1789603200


def fit_cross(x, y, fold, early):
    s = np.empty(len(y))
    for k in range(2):
        mask = (fold != k) & early
        model = lgb.train(
            dict(
                objective="binary",
                learning_rate=0.055,
                num_leaves=24,
                min_data_in_leaf=140,
                lambda_l2=16,
                max_bin=63,
                verbosity=-1,
                num_threads=3,
                deterministic=True,
                force_col_wise=True,
                seed=712,
            ),
            lgb.Dataset(x[mask], label=y[mask]),
            num_boost_round=160,
        )
        s[fold == k] = model.predict(x[fold == k], num_threads=3)
    return s


def pools(t, group, donors, r, shift=0):
    out = []
    for horizon in (1800, 21600):
        result = np.zeros(len(t))
        for g in np.unique(group):
            ix = np.flatnonzero(group == g)
            d = ix[donors[ix]]
            td = t[d]
            cs = np.r_[0, r[d].cumsum()]
            high = np.searchsorted(td, t[ix] - shift, side="left")
            low = np.searchsorted(td, t[ix] - shift - horizon, side="left")
            result[ix] = (cs[high] - cs[low]) / (high - low + 16)
        out.append(result)
    return out


def calibrated(s, add, y, mask):
    scale = add[mask].std(0).clip(0.015)
    a = add / scale
    x = np.column_stack((np.ones(len(s)), logit(s.clip(0.005, 0.995)), a))
    xx = x[mask]
    yy = y[mask]

    def obj(b):
        p = xx @ b
        return np.mean(np.logaddexp(0, p) - yy * p) + 0.002 * np.sum(
            b[2:] ** 2
        ), xx.T @ (expit(p) - yy) / len(yy) + 0.004 * np.r_[0.0, 0.0, b[2:]]

    fit = minimize(
        obj, np.r_[0.0, 1.0, np.zeros(a.shape[1])], jac=True, method="L-BFGS-B"
    )
    assert fit.success
    return expit(x @ fit.x)


def auc(y, s):
    a = y.sum()
    b = len(y) - a
    return float((rankdata(s)[y].sum() - a * (a + 1) / 2) / (a * b))


def metrics(s, m, y, strong, zb, zn, random, za, pit):
    ix = np.flatnonzero(m)
    if not len(ix):
        return {}
    top = ix[np.argsort(-s[ix], kind="stable")[: max(1, len(ix) // 4)]]
    a = ix[y[ix] | strong[ix]]
    split = top[abs(za[top]) <= 1.282]
    return dict(
        feeds=len(ix),
        auc=auc(y[ix], s[ix]),
        auc_clear=auc(y[a], s[a]),
        brier=float(np.mean((s[ix] - y[ix]) ** 2)),
        loss=float(np.mean(np.where(y[ix], -np.log(s[ix]), -np.log1p(-s[ix])))),
        random_auc=auc(random[ix], s[ix]),
        prevalence=float(y[ix].mean()),
        top_quarter=dict(
            feeds=len(top),
            compatible=float(y[top].mean()),
            strong=float(strong[top].mean()),
            average_pit=float(pit[top].mean()),
            strong_on_independent_half=float((zb[top] > 1.645).mean()),
            strong_on_permuted_half=float((zn[top] > 1.645).mean()),
            central_a_n=len(split),
            strong_b_given_central_a=float((zb[split] > 1.645).mean()),
            permuted_b_given_central_a=float((zn[split] > 1.645).mean()),
        ),
    )


def main():
    fr = (
        pl.read_parquet(WORK / "frame.parquet")
        .filter((pl.col("n") >= 8) & pl.col("informative") & (pl.col("user_id") > 0))
        .sort("timestamp", "feed_id")
    )
    n, market, uid, t = [
        fr[k].to_numpy().astype("i8") for k in ["n", "market", "user_id", "timestamp"]
    ]
    y, strong, random = [
        fr[k].to_numpy().astype(bool)
        for k in ["central80", "strong95", "random_central80"]
    ]
    za, zb, zn, pit = [fr[k].to_numpy() for k in ["za", "zb", "zn_b", "observed_pit"]]
    levels, inv = np.unique(uid, return_inverse=True)
    rng = np.random.default_rng(202611207)
    fold = rng.integers(2, size=len(levels))[inv]
    donor = rng.random(len(levels))[inv] < 0.5
    cal = t < FIT
    # The recipient set uses at most one target per known buyer in the entire chronology.
    last = np.zeros(len(levels), int)
    np.maximum.at(last, inv, np.arange(len(t)))
    recv = np.zeros(len(t), bool)
    recv[last] = True
    recv &= ~donor
    prev = (
        fr.with_row_index("row")
        .select("row", "timestamp", "user_id", "item_id")
        .sort("user_id", "timestamp", "row")
        .with_columns(
            pl.col("row").shift(1).over("user_id").alias("prior"),
            pl.col("timestamp").shift(1).over("user_id").alias("prior_time"),
            pl.col("item_id").shift(1).over("user_id").alias("prior_items"),
        )
        .filter(pl.col("prior_time") < pl.col("timestamp"))
        .with_columns(
            pl.col("item_id")
            .list.set_intersection("prior_items")
            .list.len()
            .alias("overlap")
        )
        .sort("row")
    )
    prior = np.full(len(t), -1)
    prior[prev["row"].to_numpy()] = prev["prior"].to_numpy()
    overlap = np.full(len(t), -1)
    overlap[prev["row"].to_numpy()] = prev["overlap"].to_numpy()
    columns = [
        k
        for k in fr.columns
        if k
        in [
            "n",
            "market",
            "market_share",
            "market_variety",
            "market_concentration",
            "known_user",
        ]
        or k.startswith("f")
        and k != "feed_id"
        or k.startswith("c")
        and k[1:].isdigit()
    ]
    tab = fr.select(columns).to_numpy()
    hours = (t % 86400) / 86400 * 2 * np.pi
    temporal = np.c_[np.sin(hours), np.cos(hours), t // 86400, (t // 86400) % 7]
    hist = [
        k
        for k in fr.columns
        if k.startswith(("recent_", "event_", "hist", "user_norm"))
    ]
    traffic = np.column_stack([tab, temporal, fr.select(hist).to_numpy()])
    menu = fit_cross(tab, y, fold, cal)
    base = fit_cross(traffic, y, fold, cal)
    residual = y.astype(float) - base
    placebo = residual.copy()
    # Preserve calendar day, median length class and market when swapping other-buyer residuals.
    bins = np.digitize(n, [12, 16, 24, 36, 51, 80, 120, 180])
    key = (t // 86400) * 600 + market * 10 + bins
    for g in np.unique(key[donor]):
        sel = np.flatnonzero((key == g) & donor)
        placebo[sel] = rng.permutation(residual[sel])
    src = np.nan_to_num(fr["recent_event_source"].to_numpy(), nan=-1.0).astype(int) + 1
    groups = [np.zeros(len(t), int), market, market * 12 + bins, market * 40 + src]
    real = np.column_stack(
        [a for grp in groups for a in pools(t, grp, donor, residual)]
    )
    fake = np.column_stack([a for grp in groups for a in pools(t, grp, donor, placebo)])
    s0 = calibrated(base, np.empty((len(t), 0)), y, cal & recv)
    scores = {
        "slate_only": menu,
        "slate_history_calendar": s0,
        "local_other_buyers": calibrated(base, real, y, cal & recv),
        "matched_other_buyers_shuffle": calibrated(base, fake, y, cal & recv),
    }
    own = (prior >= 0) & (overlap == 0)
    matched = np.full(len(t), -1)
    for g in np.unique(market * 12 + bins):
        ids = np.flatnonzero((market * 12 + bins) == g)
        d = ids[donor[ids]]
        if not len(d):
            continue
        q = ids[~donor[ids]]
        idx = np.searchsorted(t[d], t[q], side="right") - 1
        ok = (idx >= 0) & (np.abs(t[d[idx.clip(0)]] - t[q]) < 86400)
        matched[q[ok]] = d[idx[ok]]
    own &= matched[prior.clip(0)] >= 0
    qnew = np.flatnonzero(own)
    p = prior[qnew]
    other = matched[p]
    assert (
        np.all(t[p] < t[qnew])
        and np.all(uid[other] != uid[qnew])
        and np.all(t[other] < t[qnew])
    )
    support = np.column_stack(
        (
            np.sqrt(n[p]),
            np.log1p(t[qnew] - t[p]),
            base[p],
            market[p] == market[qnew],
            n[p] >= 120,
        )
    )
    ownx = residual[p]
    ctrl = residual[other]

    def with_order(source):
        return np.column_stack(
            (support, source, source * np.minimum(3, np.sqrt(n[p] / 50)))
        )

    own_scores = {}
    for name, fields in [
        ("previous_composition", support),
        ("own_previous_order", with_order(ownx)),
        ("matched_previous_order", with_order(ctrl)),
    ]:
        own_scores[name] = calibrated(
            base[qnew], fields, y[qnew], cal[qnew] & recv[qnew]
        )
    out = {}
    for label, sel in [("middle", (t >= FIT) & (t < LATE)), ("late", t >= LATE)]:
        out[label] = {}
        for b, band in [
            ("8_23", (n >= 8) & (n <= 23)),
            ("24_50", (n >= 24) & (n <= 50)),
            ("8_50", n <= 50),
            ("51_119", (n > 50) & (n < 120)),
            ("120plus", n >= 120),
        ]:
            ix = sel & recv & band
            m = {
                k: metrics(v, ix, y, strong, zb, zn, random, za, pit)
                for k, v in scores.items()
            }
            ii = ix[qnew]
            if ii.sum() >= 30:
                for k, v in own_scores.items():
                    m[k] = metrics(
                        v,
                        ii,
                        y[qnew],
                        strong[qnew],
                        zb[qnew],
                        zn[qnew],
                        random[qnew],
                        za[qnew],
                        pit[qnew],
                    )
            out[label][b] = m
    saved = fr.select(
        "feed_id", "user_id", "timestamp", "n", "market", "central80", "rho", "strong95"
    ).with_columns(
        pl.Series("receiver", recv),
        pl.Series("market_traffic_score", scores["local_other_buyers"]),
        pl.Series("history_calendar_score", s0),
        pl.Series("menu_score", menu),
        pl.Series("za", za),
        pl.Series("zb", zb),
        pl.Series("null_zb", zn),
    )
    saved.write_parquet(WORK / "posterior.parquet")
    record = dict(
        universe=len(t),
        known_buyers=len(levels),
        source_fit_rows=int(cal.sum()),
        fit_target_buyers=int((cal & recv).sum()),
        donor_buyers=int(len(np.unique(uid[donor]))),
        disjoint_repeat_targets=int((own & recv).sum()),
        fit_repeat_buyers=int((own & recv & cal).sum()),
        own_held_middle=int((own & recv & (t >= FIT) & (t < LATE)).sum()),
        own_held_late=int((own & recv & (t >= LATE)).sum()),
        waves=out,
    )
    (HERE / "results.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )
    for wave, w in out.items():
        print(
            wave,
            [
                (
                    k,
                    round(v["auc"], 5),
                    round(v["top_quarter"]["compatible"], 4),
                    v["feeds"],
                )
                for k, v in w["8_50"].items()
            ],
            flush=True,
        )


if __name__ == "__main__":
    main()
