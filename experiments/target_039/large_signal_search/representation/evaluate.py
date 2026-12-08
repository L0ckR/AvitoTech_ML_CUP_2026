"""Fit an exposure-adjusted collaborative residual on earlier randomized feeds."""

import json
import numpy as np
import polars as pl
from scipy.optimize import minimize
from experiments.target_039.learner.fit import OOF, SEEDS, FIT_END, KEYS
from experiments.target_039.position_permutation.mid_refit.evaluate import reference
from experiments.neural_fulltrain_20261117.compare import ordinal, per_feed_ndcg, paired_bootstrap
from .edges import HERE, WORK, validation


def fit_loss(x, y, start, offset, prior=2.0):
    counts = np.add.reduceat(y, start)
    labels = y / np.repeat(counts, np.diff(np.r_[start, len(y)]))
    size = np.diff(np.r_[start, len(y)])

    def fun(b):
        z = offset + x @ b
        m = np.maximum.reduceat(z, start)
        exp = np.exp(z - np.repeat(m, size))
        total = np.add.reduceat(exp, start)
        loss = (np.log(total) + m - np.add.reduceat(labels * z, start)).sum() + 0.5 * prior * b @ b
        return loss, x.T @ (exp / np.repeat(total, size) - labels) + prior * b

    result = minimize(fun, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True, bounds=None)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def run(semantic=False):
    features = pl.read_parquet(
        WORK / ("semantic-features.parquet" if semantic else "features.parquet")
    ).sort(KEYS)
    feeds = (
        validation()
        .select("feed_id", "user_id", "timestamp", "item_id", "target")
        .explode("item_id", "target")
        .sort(KEYS)
    )
    base, meta, _, current, _, _, _ = reference()
    assert features.select(KEYS).equals(feeds.select(KEYS))
    held = feeds["timestamp"].to_numpy() > FIT_END
    train = ~held & ~np.isin(
        feeds["user_id"].to_numpy(), meta.filter(pl.col("user_id") > 0)["user_id"].to_numpy()
    )
    feed = feeds["feed_id"].to_numpy()
    item = feeds["item_id"].to_numpy()
    y = feeds["target"].to_numpy()
    eligible = ~held
    assert feeds.filter(held).select(KEYS).cast(base.select(KEYS).schema).equals(base.select(KEYS))
    ranks = np.zeros(len(feeds))
    for seed in SEEDS:
        s = pl.read_parquet(OOF / f"oof_nn_seed-{seed}.parquet").sort(KEYS)
        assert s.select(KEYS).equals(feeds.filter(eligible).select(KEYS))
        ranks[eligible] += ordinal(feed[eligible], item[eligible], s["score"].to_numpy())
    ranks[eligible] = ordinal(feed[eligible], item[eligible], ranks[eligible])
    ranks[held] = current
    _, starts, n = np.unique(feed, return_index=True, return_counts=True)
    position = np.repeat(n, n) + 1 - ranks
    # The offset is strictly monotone for the fitted coefficients observed here.
    design = np.column_stack((-np.log(position), -np.log1p(position / 10)))
    training_start = np.r_[0, 1 + np.flatnonzero(np.diff(feed[train]))]
    beta = fit_loss(design[train], y[train], training_start, np.zeros(train.sum()))
    offset = design @ beta
    if semantic:
        cols = [f"c{i}_{k}" for i in range(2) for k in ("average", "recent", "max")]
        hypothesis = features.select(cols).to_numpy().astype(float)
        support = (hypothesis != 0).any(axis=1)
        pop = features.select("c0_prior", "c1_prior").to_numpy().astype(float)
    else:
        hypothesis = np.log1p(features.select("pos", "neg", "pos_recent", "neg_recent").to_numpy()).astype(
            float
        )
        support = (hypothesis > 0).any(axis=1)
        pop = np.column_stack(
            (
                support,
                np.log1p(features.select("pos_frequency", "neg_frequency").to_numpy()) * support[:, None],
            )
        )
    scores = {}
    params = {}
    for name, xx in [("popularity_control", pop), ("choice_edges", np.column_stack((pop, hypothesis)))]:
        xbeta = fit_loss(xx[train], y[train], training_start, offset[train], prior=3.0)
        params[name] = xbeta.tolist()
        scores[name] = offset[held] + xx[held] @ xbeta
    f, i, t = feed[held], item[held], y[held]
    lower = per_feed_ndcg(f, t, current)[1]
    under = support[held]
    baseline = per_feed_ndcg(f, t, ordinal(f, i, offset[held]))[1]
    np.testing.assert_allclose(lower, baseline, rtol=0, atol=1e-12)
    per = {name: per_feed_ndcg(f, t, ordinal(f, i, pred))[1] for name, pred in scores.items()}
    per["incumbent"] = lower
    if not semantic:
        oracle = np.where(under, np.where(t > 0, 1e6, -1e6), current)
        per["support_ceiling"] = per_feed_ndcg(f, t, oracle)[1]
    wave = {}
    for name, flag in [("early", True), ("late", False)]:
        row = base["tuning"].to_numpy() == flag
        m = meta["tuning"].to_numpy() == flag
        wave[name] = {
            "n": int(m.sum()),
            "rows": int(row.sum()),
            "supported_candidates": int(under[row].sum()),
            "supported_pos": int(t[row] @ under[row].astype(np.int64)),
            "positives": int(t[row].sum()),
            "supported_feeds": int(np.unique(f[row & under]).size),
            "mean_ndcg": {k: float(v[m].mean()) for k, v in per.items()},
            "delta": {k: float((v[m] - lower[m]).mean()) for k, v in per.items()},
            "enhanced_vs_control": float((per["choice_edges"][m] - per["popularity_control"][m]).mean()),
            "paired": paired_bootstrap(
                per["choice_edges"][m] - lower[m], meta["user_cluster"].to_numpy()[m]
            ),
        }
    out = {
        "build": json.loads((WORK / "build.json").read_text()),
        "fit_feeds": int(len(training_start)),
        "rank_curve": beta.tolist(),
        "fit_rows_supported": int(support[train].sum()),
        "coefficients": params,
        "waves": wave,
    }
    (HERE / ("semantic-results.json" if semantic else "results.json")).write_text(
        json.dumps(out, indent=2) + "\n"
    )
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--semantic", action="store_true")
    run(parser.parse_args().semantic)
