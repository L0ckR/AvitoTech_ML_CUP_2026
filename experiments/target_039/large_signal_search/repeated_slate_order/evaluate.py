"""Measure exact-pair priority transfer and choice on separate source and official query slates."""

import json
import numpy as np
import polars as pl
from .stage import HERE, WORK, SHARED, FEATURE
from ..all_shards_boost.evaluate import raw_inputs
from ..cross_category_audience.evaluate import combine
from ..choice_expert.evaluate import (
    centered,
    components,
    FIT_END,
    TUNE_END,
    ranked_metrics,
    official_scorer,
)
from ..full_list_sampling.evaluate import pairwise
from ..exact_covisits.recent.release import depths


def fit_ridge(x, y, w):
    scale = np.sqrt(np.average(x * x, axis=0, weights=w)).clip(0.01)
    z = x / scale
    ww = w / w.sum()
    b = np.linalg.solve(
        (z * ww[:, None]).T @ z + 0.01 * np.eye(z.shape[1]), (z * ww[:, None]).T @ y
    )
    return b / scale


def main():
    q = pl.read_parquet(WORK / "query.parquet")
    prior = np.load(WORK / "prior.npy")
    vote = np.fromfile(WORK / "vote.bin", dtype="f4").reshape(-1, 10)
    assert len(vote) == len(q)
    qid = q["q"].to_numpy()
    f = q["feed_id"].to_numpy()
    i = q["item_id"].to_numpy()
    cat = q["category_id"].to_numpy()
    start, n = components(qid)
    assert np.array_equal(np.arange(len(start)), qid[start])
    apply_center = lambda a: np.column_stack(
        [centered(z.astype("f8"), start, n) for z in a.T]
    ).astype("f4")
    # The common rank already includes each item's own historical residual and current observed retrieval features.
    common = apply_center(
        np.column_stack((prior, q.select(FEATURE).to_numpy(), np.log1p(vote[:, :2])))
    )
    extra = {
        name: apply_center(vote[:, a : a + 4]) for name, a in [("true", 2), ("sham", 6)]
    }
    held = q["split"].to_numpy() == "held"
    v = ~held
    pr = q["priority"].to_numpy()
    y = pr - prior[:, 0] - prior[:, 1]
    y = centered(y, start, n)
    ts = q["timestamp"].to_numpy()
    cut = np.median(ts[start][held[start]])
    train = held & (ts <= cut)
    test = held & (ts > cut)
    hist = (
        pl.read_parquet(SHARED / "query.parquet")
        .filter(pl.col("wave") == "h")
        .select("feed_id", "item_id", "target")
        .unique(["feed_id", "item_id"])
    )
    hkeys = q.filter(pl.Series(held)).select("feed_id", "item_id")
    hlabel = hkeys.join(
        hist,
        on=["feed_id", "item_id"],
        how="left",
        maintain_order="left",
        validate="1:1",
    )["target"]
    assert not hlabel.null_count()
    y_click = np.zeros(len(q), "i1")
    y_click[held] = hlabel.to_numpy()
    weights = 1 / np.repeat(n, n)
    zmap = {}
    parameters = {}
    for arm, x in [
        ("common", common),
        ("true", np.column_stack((common, extra["true"]))),
        ("sham", np.column_stack((common, extra["sham"]))),
    ]:
        coef = fit_ridge(x[train], y[train], weights[train])
        parameters[arm] = coef.tolist()
        zmap[arm] = prior[:, 0] + prior[:, 1] + x @ coef
    corr = {}
    groups = np.flatnonzero(test[start])
    for k, sc in zmap.items():
        truth = []
        scores = []
        action = []
        near_rank = []
        for g in groups:
            aa = start[g]
            idx = np.arange(aa, aa + n[g])
            # Each adjacent pair in the predicted common order is a difficult, observed comparison.
            ids = idx[(vote[idx, 0] > 0) & (i[idx] > 0)]
            if len(ids) < 2:
                continue
            uu = ids[np.lexsort((i[ids], zmap["common"][ids], cat[ids]))]
            a, b = uu[:-1], uu[1:]
            same = cat[a] == cat[b]
            a, b = a[same], b[same]
            if not len(a):
                continue
            truth.append(pr[a] - pr[b])
            scores.append(sc[a] - sc[b])
            action.append(y_click[a].astype("f4") - y_click[b])
            near_rank.append(zmap["common"][a] - zmap["common"][b])

        def calc(y, z, use):
            yn = y[use]
            zn = z[use]
            return dict(
                pairs=len(yn), acc=float(np.mean((yn * zn > 0) + 0.5 * (zn == 0)))
            )

        truth, scores, action, near_rank = map(
            np.concatenate, (truth, scores, action, near_rank)
        )
        corr[k] = dict(
            priority_all=calc(truth, scores, truth != 0),
            priority_close=calc(truth, scores, (truth != 0) & (abs(near_rank) < 0.1)),
            actual_choice=calc(action, scores, action != 0),
            source_mse=float(
                np.average((pr[test] - sc[test]) ** 2, weights=weights[test])
            ),
        )
    raw, fit, base, _ = raw_inputs()
    np.testing.assert_array_equal(f[v], raw["feed_id"])
    np.testing.assert_array_equal(i[v], raw["item_id"])
    ff, ii, yy, t = [
        raw[k].to_numpy() for k in ["feed_id", "item_id", "target", "timestamp"]
    ]
    all_scores = {"base": base}
    cal = {}
    # Primary uses the change in rank estimates when the contextual measurements are added.
    for k in ("true", "sham"):
        for label, cols in [
            (k, [(zmap[k] - zmap["common"])[v]]),
            (
                k + "_direct",
                [
                    vote[v, j]
                    for j in range(2 if k == "true" else 6, 6 if k == "true" else 10)
                ],
            ),
        ]:
            all_scores[label], cal[label] = combine(
                base.astype("f8"), cols, yy, fit, ff
            )
    judge = official_scorer()
    waves = {}
    for name, m in [("early", (t > FIT_END) & (t <= TUNE_END)), ("late", t > TUNE_END)]:
        ft, it, yb = ff[m], ii[m], yy[m]
        b = base[m]
        score = {}
        ct = vote[v][m]
        rd = depths(b, ft, it, yb)
        for k, z in all_scores.items():
            z = z[m]
            nd, top = ranked_metrics(z, ft, it, yb)
            ref = judge(pl.DataFrame(dict(target=yb, feed_id=ft, score=z)))["ndcg"]
            np.testing.assert_allclose(np.mean(nd), ref, atol=1e-12, rtol=0)
            score[k] = dict(ndcg=ref, **pairwise(z, b, ft, it, yb))
        cov = {}
        for k, mask in [
            ("any", ct[:, 0] > 0),
            ("at_least_two_past_buyers", ct[:, 0] >= 2),
            ("repeated_three_or_more_ids", ct[:, 1] > 0),
        ]:
            oracle = b.astype("f8") + np.where(yb > 0, 500.0, -500.0) * mask
            od, _ = ranked_metrics(oracle, ft, it, yb)
            cov[k] = dict(
                candidates=int(mask.sum()),
                positive=int(yb[mask].sum()),
                deep_positive=int(np.sum(mask & (yb > 0) & (rd > 30))),
                oracle_delta=float(od.mean() - score["base"]["ndcg"]),
            )
        waves[name] = dict(
            scores=score,
            coverage=cov,
            true_vs_sham=pairwise(
                all_scores["true"][m], all_scores["sham"][m], ft, it, yb
            ),
        )
    receipt = dict(
        source_fit_feeds=int(train[start].sum()),
        source_hold_feeds=int(test[start].sum()),
        source_boundary=int(cut),
        source=corr,
        rank_coefficients=parameters,
        calibration=cal,
        waves=waves,
    )
    (HERE / "results.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )
    print("held", corr, flush=True)
    print(
        {
            w: {k: d["full_ndcg_delta"] for k, d in r["scores"].items()}
            for w, r in waves.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
