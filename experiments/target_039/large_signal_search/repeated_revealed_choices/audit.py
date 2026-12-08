"""Rebuild previous and current comparisons independently from raw logged offers."""

import json
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit
from .data import HERE, WORK, FILES, OLD, RAW_TRAIN, embeddings
from .fit import read_source, vec


def comparison(feed, pos_id, neg_id, earliest):
    iid = np.array(feed["item_id"])
    ix = np.array(feed["item_id__embedding_idx"])
    cat = np.array(feed["category_id"])
    y = np.array(feed["target"])
    p = np.array(feed["pos"])
    good = (iid > 0) & (ix >= 0) & (cat >= 0)
    eligible = []
    for idx in np.flatnonzero(good & (y > 0)):
        neg = np.flatnonzero(
            good
            & (y == 0)
            & (cat == cat[idx])
            & (p < p[idx])
            & (p >= p[idx] - 5)
            & (iid != iid[idx])
            & (ix != ix[idx])
        )
        if len(neg):
            neg = neg[np.lexsort((iid[neg], p[neg]))][-1]
            eligible.append(
                (int(p[idx] - p[neg]), p[idx], iid[idx], iid[neg], cat[idx])
            )
    wanted = [x for x in eligible if x[2] == pos_id and x[3] == neg_id]
    assert len(wanted) == 1
    if earliest:
        same = [x for x in eligible if x[4] == wanted[0][4]]
        assert sorted(same)[0] == wanted[0]


def main():
    h, d, early, _ = read_source()
    rr = np.random.default_rng(1317)
    rows = d[rr.choice(len(d), 96, replace=False)].to_dicts()
    allkeys = sorted(
        set(row[k] for row in rows for k in ["prior_feed", "donor_feed", "feed_id"])
    )
    fields = [
        "feed_id",
        "user_id",
        "timestamp",
        "item_id",
        "item_id__embedding_idx",
        "pos",
        "category_id",
        "target",
    ]
    raw = (
        pl.scan_parquet(FILES)
        .filter(pl.col("feed_id").is_in(pl.Series(allkeys).implode()))
        .select(fields)
        .collect()
    )
    lookup = {z["feed_id"]: z for z in raw.to_dicts()}
    for z in rows:
        for key, pref, later in [
            ("prior_feed", "a_", True),
            ("donor_feed", "d_", True),
            ("feed_id", "", False),
        ]:
            origin = lookup[z[key]]
            comparison(origin, z[pref + "idp"], z[pref + "idm"], later)
            assert origin["user_id"] == z["donor_uid" if pref == "d_" else "user_id"]
            assert (
                origin["timestamp"]
                == z[
                    {
                        "prior_feed": "prior_timestamp",
                        "donor_feed": "donor_timestamp",
                        "feed_id": "timestamp",
                    }[key]
                ]
            )
    bank = embeddings(RAW_TRAIN)

    def gather(k):
        return vec(d[k].to_numpy(), bank)

    b = gather("ixp") - gather("ixm")
    sa = (gather("a_ixp") * b).sum(1)
    own = ((gather("a_ixp") - gather("a_ixm")) * b).sum(1)
    don = ((gather("d_ixp") - gather("d_ixm")) * b).sum(1)
    feed = d["feed_id"].to_numpy()

    def balanced(keys):
        _, idx, n = np.unique(keys, return_inverse=True, return_counts=True)
        w = 1 / n[idx]
        return w / w.sum()

    def one(cols):
        x = np.column_stack(cols)
        fit = early
        w = balanced(feed[fit])
        x0 = x[fit]

        def loss(coef):
            margin = x0 @ coef
            return np.logaddexp(0.0, -margin) @ w + 0.001 * (coef @ coef), x0.T @ (
                -expit(-margin) * w
            ) + 0.002 * coef

        res = minimize(loss, np.zeros(len(cols)), jac=True, method="BFGS")
        assert res.success
        z = x[~early] @ res.x
        ww = balanced(feed[~early])
        return dict(
            coef=res.x.tolist(),
            held_accuracy=float(((z > 0) + 0.5 * (z == 0)) @ ww),
            held_logloss=float(np.logaddexp(0.0, -z) @ ww),
        )

    fits = {
        name: one(cols)
        for name, cols in [
            ("positive", [sa]),
            ("positive_and_own", [sa, own]),
            ("positive_and_donor", [sa, don]),
        ]
    }
    parts = {}
    for name, keep in [
        ("all", ~early),
        ("Apositive_cosine_difference_at_most_002", (~early) & (np.abs(sa) <= 0.02)),
    ]:
        w = balanced(feed[keep])
        parts[name] = dict(
            pairs=int(keep.sum()),
            buyers=len(np.unique(feed[keep])),
            positive=float(((sa[keep] > 0) + 0.5 * (sa[keep] == 0)) @ w),
            own=float(((own[keep] > 0) + 0.5 * (own[keep] == 0)) @ w),
            donor=float(((don[keep] > 0) + 0.5 * (don[keep] == 0)) @ w),
        )
    current = (
        pl.read_parquet(WORK / "official-scores.parquet")
        .group_by("feed_id")
        .agg(
            pl.col("own_support").any().alias("own_support"),
            pl.col("common").any().alias("common"),
        )
    )
    val = pl.read_parquet(OLD / "val-pairs.parquet").join(current, on="feed_id")
    med = {}
    for name, frame in [
        ("source", d.unique("feed_id")),
        ("official_own", val.filter(pl.col("own_support"))),
        ("official_common", val.filter(pl.col("common"))),
    ]:
        gap = (
            frame["timestamp"].to_numpy().astype("i8")
            - frame["prior_timestamp"].to_numpy()
        ) / 86400
        med[name] = dict(
            feeds=len(gap),
            median_days=float(np.median(gap)),
            quartiles=np.quantile(gap, [0.25, 0.75]).tolist(),
        )
    out = dict(
        independent_pairs=len(rows) * 3,
        source_and_donor_source_owners_checked=len(rows) * 3,
        raw_simple_transfer=fits,
        ambiguous=parts,
        time_gap=med,
    )
    (HERE / "audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out, flush=True)


if __name__ == "__main__":
    main()
