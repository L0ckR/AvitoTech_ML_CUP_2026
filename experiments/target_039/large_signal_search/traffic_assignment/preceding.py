"""Repeat the individual persistence test with truly adjacent past displays in the full 512-shard roster."""

import json
from pathlib import Path
import numpy as np
import polars as pl
import lightgbm as lgb
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from features import candidate_features
from .stage import HERE, WORK, stats
from .evaluate import FIT, LATE, calibrated, auc
from ..market.graph import RAW_TRAIN
from ...production_policy_distillation.measure import FEATURES


def main():
    allpairs = Path("/tmp/avito-forecast-state-full")
    endpoints = (
        pl.scan_parquet(WORK / "frame.parquet")
        .filter(
            (pl.col("n") >= 8)
            & (pl.col("n") <= 50)
            & (pl.col("user_id") > 0)
            & pl.col("informative")
        )
        .select(
            pl.col("feed_id").alias("next_feed_id"),
            pl.col("item_id").alias("new_items"),
        )
        .collect()
    )
    prior = (
        pl.scan_parquet(allpairs / "roster.parquet")
        .filter(pl.col("timestamp") >= 1788825600)
        .join(endpoints.lazy(), on="next_feed_id", how="inner")
        .collect()
    )
    anchor = (
        pl.scan_parquet(allpairs / "anchors.parquet")
        .filter(pl.col("feed_id").is_in(prior["feed_id"].implode()))
        .drop("target")
        .collect()
        .join(
            prior.select(
                "feed_id", "next_feed_id", "new_items", "next_timestamp", "gap"
            ),
            on="feed_id",
            validate="1:1",
        )
        .filter(
            (pl.col("pos").list.n_unique() == pl.col("pos").list.len())
            & (pl.col("pos").list.len() >= 8)
            & (pl.col("item_id").list.set_intersection("new_items").list.len() == 0)
        )
        .drop("new_items")
        .sort("feed_id")
    )
    assert anchor["user_id"].n_unique() == len(anchor)
    path = WORK / "adjacent-input.parquet"
    anchor.write_parquet(path)
    rec = pl.read_parquet(WORK / "posterior.parquet").rename(
        {"feed_id": "next_feed_id"}
    )
    assert len(
        rec.select("next_feed_id").join(
            anchor.select("next_feed_id"), on="next_feed_id", how="inner"
        )
    ) == len(anchor)
    keys = (
        anchor.select(
            "feed_id", "next_feed_id", "timestamp", "next_timestamp", "gap", "user_id"
        )
        .join(
            rec.select(
                "next_feed_id",
                pl.col("user_id").alias("check"),
                "n",
                "market",
                "central80",
                "strong95",
                "history_calendar_score",
            ),
            on="next_feed_id",
            validate="1:1",
        )
        .sort("feed_id")
    )
    assert (keys["check"] == keys["user_id"]).all() and (
        keys["timestamp"] < keys["next_timestamp"]
    ).all()
    meta = json.loads((RAW_TRAIN / "item_embeddings/data.meta").read_text())
    bank = np.memmap(
        RAW_TRAIN / "item_embeddings/data.memmap",
        mode="r",
        dtype=meta["dtype"],
        shape=tuple(meta["shape"]),
    )
    x = candidate_features(path, bank).sort("feed_id", "pos")
    tree = lgb.Booster(
        model_file=str(
            HERE.parents[1] / "position_permutation" / "position_teacher.txt"
        )
    )
    score = tree.predict(x.select(FEATURES).to_numpy(order="c"), num_threads=3)
    n, market, gap, ts, time = [
        keys[k].to_numpy().astype(int)
        for k in ("n", "market", "gap", "timestamp", "next_timestamp")
    ]
    cnt = x.group_by("feed_id", maintain_order=True).len().sort("feed_id")
    assert np.array_equal(cnt["feed_id"], keys["feed_id"])
    length = cnt["len"].to_numpy().astype(int)
    off = np.r_[0, np.cumsum(length)]
    rank = []
    for a, b in zip(off[:-1], off[1:]):
        r = rankdata(score[a:b])
        q = np.arange(len(r), 0, -1, dtype="f8")
        z = 0.0 if r.std() < 1e-8 else np.corrcoef(q, r)[0, 1] * np.sqrt(len(r) - 1)
        rank.append(z)
    rank = np.asarray(rank)
    fp = stats(anchor)
    prev_market = fp["market"].to_numpy()
    base = keys["history_calendar_score"].to_numpy()
    y = keys["central80"].to_numpy()
    clear = y | keys["strong95"].to_numpy()
    # Prior composition is exposed identically in each arm.
    cov = (
        fp.select(
            "market_share",
            "market_concentration",
            "market_variety",
            "history_market32",
            "hist_n",
            "f1_mean",
            "f2_mean",
            "f3_mean",
            "f4_mean",
            "f5_mean",
        )
        .to_numpy()
        .astype(float)
    )
    cov = np.nan_to_num(cov)
    cov[:, 4] = np.log1p(cov[:, 4])
    cov = np.column_stack((cov, np.log1p(gap), np.log(length), prev_market == market))
    past = np.column_stack(
        (
            np.log(length),
            np.log1p(gap),
            ts / 86400,
            fp["market_share"].to_numpy(),
            np.log1p(fp["hist_n"].to_numpy()),
        )
    )
    past = (past - np.median(past, axis=0)) / np.maximum(0.01, past.std(0))
    rng = np.random.default_rng(61207)
    other = np.full(len(y), -1)
    for m in np.unique(prev_market):
        ix = np.flatnonzero(prev_market == m)
        if len(ix) < 2:
            continue
        tree = cKDTree(past[ix])
        _, near = tree.query(past[ix], k=min(40, len(ix)))
        for j, candidates in enumerate(near):
            d = ix[candidates]
            q = ix[j]
            d = d[(d != q) & (ts[d] < time[q]) & (np.abs(ts[d] - ts[q]) <= 86400)]
            if len(d):
                other[q] = d[0]
    good = other >= 0
    assert np.all(
        keys["user_id"].to_numpy()[good] != keys["user_id"].to_numpy()[other[good]]
    )
    fit = good & (time < FIT)

    def witness(z):
        return np.column_stack(
            (
                z.clip(-3, 4),
                abs(z) <= 1.282,
                z >= 2.58,
                (abs(z) <= 1.282) * (length >= 120),
            )
        )

    model = {
        "composition": calibrated(base, cov, y, fit),
        "own_order": calibrated(base, np.column_stack((cov, witness(rank))), y, fit),
        "matched_order": calibrated(
            base, np.column_stack((cov, witness(rank[other.clip(0)]))), y, fit
        ),
    }

    def details(ix):
        out = {}
        for k, s in model.items():
            top = np.flatnonzero(ix)
            top = top[np.argsort(-s[top])[: len(top) // 4]]
            out[k] = dict(
                auc=auc(y[ix], s[ix]),
                clear_auc=auc(y[ix & clear], s[ix & clear]),
                brier=float(((s[ix] - y[ix]) ** 2).mean()),
                top_quarter_central=float(y[top].mean()),
            )
        return dict(n=int(ix.sum()), scores=out)

    result = dict(
        roster_512=len(
            pl.read_parquet(allpairs / "roster.parquet", columns=["feed_id"])
        ),
        eligible_short=len(prior),
        disjoint_eligible=len(anchor),
        matched=int(good.sum()),
        fit=int(fit.sum()),
    )
    for w, m in [("middle", (time >= FIT) & (time < LATE)), ("late", time >= LATE)]:
        result[w] = {
            "all": details(good & m),
            "long_anchor": details(good & m & (length >= 120)),
        }
    (HERE / "adjacent512.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
