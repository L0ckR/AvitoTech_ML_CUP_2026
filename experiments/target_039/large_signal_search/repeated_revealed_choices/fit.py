"""Fit a regularized bilinear preference transfer against the actual repeated choice."""

import json
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit
from .data import HERE, WORK, OLD, F, RAW_TRAIN, RAW_VAL, embeddings, CUT

ARMS = ["own", "only_positive", "donor"]


def attach(frame, h, ro):
    d = frame.join(ro, on="feed_id", how="inner", validate="m:1")
    for prefix, key in [("a", "prior_feed"), ("d", "donor_feed")]:
        d = d.join(
            h.rename(
                {
                    k: key if k == "feed_id" else prefix + "_" + k
                    for k in h.columns
                    if k != "category_id"
                }
            ),
            on=[key, "category_id"],
            how="left",
            validate="m:1",
        )
    return d


def eligible(d, source):
    original = ["idp", "idm"] if source else ["item_id"]
    valid = []
    for pref in ["a", "d"]:
        ok = pl.col(pref + "_ixp").is_not_null()
        for k in original:
            for s in ["idp", "idm"]:
                ok &= pl.col(k) != pl.col(pref + "_" + s)
        if not source:
            ok &= pl.col("item_id__embedding_idx") >= 0
        valid.append(d.select(ok.fill_null(False)).to_series().to_numpy())
    return valid


def vec(idx, bank):
    ix = np.asarray(idx, dtype="i4")
    v = bank[ix.clip(0)].astype("f4")
    v[ix < 0] = 0
    return v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-8)


def get(d, key):
    return d[key].fill_null(-1).to_numpy()


def basis(d, train):
    x = np.concatenate(
        [vec(get(d, k)[train], embeddings(RAW_TRAIN)) for k in ["ixp", "ixm"]]
    )
    mu = x.mean(0)
    v = x - mu
    eigenvalues, u = np.linalg.eigh((v.T @ v) / len(v))
    b = u[:, -20:] / np.sqrt(eigenvalues[-20:].clip(1e-4))
    return mu, b


def coordinates(d, ixcode, fields, bank, p):
    raw = vec(get(d, ixcode), bank)
    c = np.clip((raw - p[0]) @ p[1], -4.0, 4.0)
    numeric = (
        d.select([pl.col(k).fill_null(0) for k in fields]).to_numpy().astype("f4") * 3
    )
    return np.column_stack([c, numeric]), raw


def right(d, source, p):
    if source:
        q, raw = coordinates(d, "ixp", [k + "p" for k in F], embeddings(RAW_TRAIN), p)
        m, mraw = coordinates(d, "ixm", [k + "m" for k in F], embeddings(RAW_TRAIN), p)
        return q - m, raw - mraw
    return coordinates(d, "item_id__embedding_idx", F, embeddings(RAW_VAL), p)


def anchors(d, p, arm):
    pre = "d_" if arm == "donor" else "a_"

    def arg(s):
        return coordinates(
            d, pre + "ix" + s, [pre + k + s for k in F], embeddings(RAW_TRAIN), p
        )

    pos, positive = arg("p")
    mn, negative = arg("m")
    return pos, positive, pos - mn, positive - negative


def design(q, raw, anchors, arm):
    pos, praw, delta, draw = anchors
    curve = [
        q,
        (pos[:, :, None] * q[:, None, :]).reshape(len(q), -1),
        (praw * raw).sum(1)[:, None],
    ]
    boundary = sum(x.shape[1] for x in curve)
    if arm != "only_positive":
        curve.extend(
            [
                (delta[:, :, None] * q[:, None, :]).reshape(len(q), -1),
                (draw * raw).sum(1)[:, None],
            ]
        )
    return np.column_stack(curve), boundary


def model(x, weights):
    rms = np.sqrt(weights @ (x * x)).clip(0.06)
    x = np.ascontiguousarray(x / rms, dtype="f8")
    weights = weights.astype("f8")

    def loss(w):
        a = x @ w
        return np.logaddexp(0, -a) @ weights + 0.1 * np.dot(w, w), x.T @ (
            -expit(-a) * weights
        ) + 0.2 * w

    res = minimize(
        loss,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 160, "ftol": 1e-10},
    )
    assert res.success
    return res.x / rms


def read_source():
    h = pl.read_parquet(WORK / "past.parquet")
    ro = pl.read_parquet(OLD / "source-pairs.parquet")
    v = pl.read_parquet(OLD / "val-pairs.parquet")
    row = pl.read_parquet(WORK / "choices.parquet")
    d = attach(row, h, ro)
    a, b = eligible(d, True)
    stats = {
        "source_matched_roster": len(ro),
        "current_choices_all": len(d),
        "own_choices": int(a.sum()),
        "common_choices": int((a & b).sum()),
        "current_choice_feeds": d["feed_id"].n_unique(),
        "own_choice_feeds": d.filter(pl.Series(a))["feed_id"].n_unique(),
        "common_choice_feeds": d.filter(pl.Series(a & b))["feed_id"].n_unique(),
    }
    d = d.filter(pl.Series(a & b))
    early = d["timestamp"].to_numpy() < CUT
    # Source target buyers are unique across the two periods. Used donor histories cannot be target observations.
    u = get(d, "user_id")
    assert (
        not np.intersect1d(u[early], u[~early]).size
        and not np.intersect1d(ro["user_id"].to_numpy(), v["user_id"].to_numpy()).size
    )
    assert (
        (d["prior_timestamp"] < d["timestamp"]).all()
        and (d["donor_return_timestamp"] < d["timestamp"]).all()
        and (d["user_id"] != d["donor_uid"]).all()
    )
    stats.update(
        early_buyers=len(np.unique(u[early])),
        late_buyers=len(np.unique(u[~early])),
        early_pairs=int(early.sum()),
        late_pairs=int((~early).sum()),
        shared_donor_prior_feeds=len(
            np.intersect1d(get(d, "donor_feed")[early], get(d, "donor_feed")[~early])
        ),
    )
    return h, d, early, stats


def evaluate_arms(h, d, early, stats):
    p = basis(d, early)
    q, raw = right(d, True, p)
    feed = d["feed_id"].to_numpy()

    def weights(f):
        _, idx, n = np.unique(f, return_inverse=True, return_counts=True)
        w = 1 / n[idx]
        return w / w.sum()

    predictions = {}
    models = {}
    for arm in ARMS:
        av = anchors(d, p, arm)
        x, cut = design(q, raw, av, arm)
        w = model(x[early], weights(feed[early]))
        models[arm] = (w, cut)
        predictions[arm] = x @ w
        if arm != "only_positive":
            predictions[arm + "_increment"] = x[:, cut:] @ w[cut:]
        if arm != "only_positive":
            predictions[arm + "_raw"] = (raw * av[3]).sum(1)
            predictions[arm + "_positive_raw"] = (raw * av[1]).sum(1)
    stats["raw_and_fitted"] = {}
    for label, sel in [("early_fit", early), ("late_held", ~early)]:
        decisions = {}
        metric = weights(feed[sel])
        ref = predictions["only_positive"][sel] > 0
        for arm, scores in predictions.items():
            z = scores[sel]
            win = (z > 0) + 0.5 * (z == 0)
            b = z > 0
            decisions[arm] = dict(
                pair_accuracy=float(win.mean()),
                feed_accuracy=float(win @ metric),
                mean_margin=float(z @ metric),
                compared_positive_fixed=int((b & ~ref).sum()),
                compared_positive_lost=int((~b & ref).sum()),
            )
        stats["raw_and_fitted"][label] = decisions
    arrays = {"pca_mean": p[0], "pca": p[1]}
    for arm, (w, cut) in models.items():
        arrays[arm] = w
        arrays[arm + "_cut"] = cut
    np.savez(WORK / "weights.npz", **arrays)
    (HERE / "source.json").write_text(json.dumps(stats, indent=2) + "\n")
    return p, models


def official_signals(h, p, models):
    d = attach(
        pl.read_parquet(WORK / "official.parquet"),
        h,
        pl.read_parquet(OLD / "val-pairs.parquet"),
    ).sort("feed_id", "item_id")
    a, don = eligible(d, False)
    outs = {
        k: np.zeros(len(d), "f4")
        for k in [
            "own",
            "only_positive",
            "donor",
            "own_raw",
            "only_positive_raw",
            "donor_raw",
            "own_increment",
            "donor_increment",
            "own_fullcoverage",
            "own_raw_fullcoverage",
        ]
    }
    for j in range(0, len(d), 8192):
        frame = d.slice(j, 8192)
        q, raw = right(frame, False, p)
        common = a[j : j + len(frame)] & don[j : j + len(frame)]
        own = a[j : j + len(frame)]
        for arm in ARMS:
            av = anchors(frame, p, arm)
            x, cut = design(q, raw, av, arm)
            w, _ = models[arm]
            value = x @ w
            slice_ = slice(j, j + len(frame))
            outs[arm][slice_] = np.where(common, value, 0)
            rawval = (raw * (av[1] if arm == "only_positive" else av[3])).sum(1)
            outs[arm + "_raw"][slice_] = np.where(common, rawval, 0)
            if arm != "only_positive":
                outs[arm + "_increment"][slice_] = np.where(
                    common, x[:, cut:] @ w[cut:], 0
                )
            if arm == "own":
                outs["own_fullcoverage"][slice_] = np.where(own, value, 0)
                outs["own_raw_fullcoverage"][slice_] = np.where(own, rawval, 0)
    d.select("feed_id", "item_id", "target").with_columns(
        pl.Series("own_support", a),
        pl.Series("common", a & don),
        *(pl.Series(k, v) for k, v in outs.items()),
    ).write_parquet(WORK / "official-scores.parquet")


def main():
    h, d, early, stats = read_source()
    print(stats, flush=True)
    p, mods = evaluate_arms(h, d, early, stats)
    official_signals(h, p, mods)


if __name__ == "__main__":
    main()
