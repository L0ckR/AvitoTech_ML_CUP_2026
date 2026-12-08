"""Compare observed peer trajectories with matched shuffled timings."""
import json

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import expit, logit

from .data import DAY, HERE, SOURCE_END, WORK
from .features import SUPPORT, TRAJECTORY
from ..catalog_demand.source import WORK as DEMAND_WORK, code
from ..choice_expert.evaluate import BINS, components, official_scorer, ranked_metrics, transfer
from ..organic_choices.evaluate import baselines
from experiments.neural_fulltrain_20261117.compare import ordinal, paired_bootstrap
from experiments.target_039.learner.fit import FIT_END, TUNE_END

SEED = 60927


def matrix(frame):
    support = frame["near_n"].to_numpy() > 0
    general = frame.select(SUPPORT).to_numpy().astype(np.float64)
    general[:, [0, 5]] = np.log1p(general[:, [0, 5]])
    shared = np.column_stack((support, general, frame["capped_tables"].to_numpy()))
    timing = {arm: frame.select([prefix + f for f in TRAJECTORY]).to_numpy().astype(np.float64)
              for arm, prefix in [("real", ""), ("shuffled", "shuffled_")]}
    return shared, timing, support


def gather_production_pairs(data):
    """Match item alternatives across held users at exactly the same recorded position."""
    d = data.with_row_index("i")
    # Calipers are fixed in pre-response fields. Both options have actual
    # recorded impression positions and belong to different buyers and ID.
    d = (d.filter((pl.col("near_n") > 0) & (pl.col("pos") > 0)
                  & (pl.col("last") - pl.col("pos") >= 3) & (pl.col("user_id") > 0))
         .with_columns((pl.col("timestamp") >= SOURCE_END + DAY).alias("held"),
                       ((pl.col("timestamp")-SOURCE_END)//(12*3600)).alias("time_bin"),
                       pl.col("n").cast(pl.Float64).log(2).floor().cast(pl.Int16).alias("width_bin"),
                       (pl.col("f4") * 5).fill_nan(0).floor().cast(pl.Int16).alias("f4_bin"),
                       (pl.col("f5") * 5).fill_nan(0).floor().cast(pl.Int16).alias("f5_bin"),
                       pl.col("item_id").hash(seed=SEED).alias("order")))
    earlier = d.filter(~pl.col("held"))["user_id"].unique()
    d = d.filter(~pl.col("held") | ~pl.col("user_id").is_in(earlier.implode()))
    # Sort then pair without replacement within outcome and stratum.
    strata = ["held", "time_bin", "pos", "category_id", "width_bin", "f4_bin", "f5_bin"]
    d = d.sort(*strata, "order", "feed_id").with_columns(
        pl.col("i").cum_count().over(*strata, "target").alias("number"))
    join = strata + ["number"]
    p = d.filter(pl.col("target") == 1).select(*join, "i")
    n = d.filter(pl.col("target") == 0).select(*join, pl.col("i").alias("other"))
    paired = p.join(n, on=join, validate="1:1")
    plus, minus, held = (paired[k].to_numpy() for k in ("i", "other", "held"))
    userid, itemid = (data[k].to_numpy() for k in ("user_id", "item_id"))
    keep = (userid[plus] != userid[minus]) & (itemid[plus] != itemid[minus])
    plus, minus, held = plus[keep], minus[keep], held[keep]
    assert not np.intersect1d(np.r_[userid[plus[~held]], userid[minus[~held]]],
                              np.r_[userid[plus[held]], userid[minus[held]]]).size
    return plus, minus, held


def production(path):
    d = pl.read_parquet(path).sort("feed_id", "pos", "item_id")
    common, times, support = matrix(d)
    propensity = np.load(DEMAND_WORK / "propensity.npy")
    uid = d["user_id"].to_numpy()
    expected = logit(propensity[1 - uid % 2, code(d)])
    shared = np.column_stack((common, expected, d["f4"], d["f5"], np.log1p(d["n"].to_numpy()),
                              np.log1p(d["last"].to_numpy()-d["pos"].to_numpy())))
    shared[~np.isfinite(shared)] = 0.
    plus, minus, held = gather_production_pairs(d)
    if (held.sum() < 1000 or (~held).sum() < 1000):
        raise ValueError(f"Insufficient exact position pairs: {(~held).sum()}, {held.sum()}")
    shared_delta = shared[plus] - shared[minus]
    timing_delta = {k: z[plus] - z[minus] for k, z in times.items()}
    x = np.concatenate([z[~held] for z in timing_delta.values()])
    shared_scale = shared_delta[~held].std(0).clip(.05)
    timing_scale = x.std(0).clip(.05)
    arms = {"common": shared_delta / shared_scale}
    for k, delta in timing_delta.items():
        arms[k] = np.column_stack((arms["common"], delta / timing_scale))
    losses, signals, coef = {}, {}, {}
    for name, features in arms.items():
        training = features[~held]
        n = len(training)

        def objective(w):
            z = training @ w
            return (np.logaddexp(0, -z).mean() + .01 * (w @ w),
                    training.T @ (expit(z) - 1) / n + .02 * w)
        fit = minimize(objective, np.zeros(features.shape[1]), jac=True, method="L-BFGS-B")
        if not fit.success:
            raise RuntimeError(fit.message)
        coef[name] = fit.x.tolist()
        signals[name] = features @ fit.x
        losses[name] = np.logaddexp(0, -signals[name][held])
    paired_signal = {}
    periods = ((~held, "early"), (held, "held"))
    for mask, name in periods:
        paired_signal[name] = {
            "pairs": int(mask.sum()),
            "feeds": int(np.unique(np.r_[d["feed_id"].to_numpy()[plus[mask]], d["feed_id"].to_numpy()[minus[mask]]]).size),
            "same_position": True,
            "both_peers_cos91": int(((d["near91_n"].to_numpy()[plus] > 0) & (d["near91_n"].to_numpy()[minus] > 0) & mask).sum()),
            "true_diff_minus_shuffled": dict(zip(TRAJECTORY, (timing_delta["real"][mask] - timing_delta["shuffled"][mask]).mean(0).tolist())),
            "accuracy": {k: float(np.mean((z[mask] > 0) + .5 * (z[mask] == 0))) for k, z in signals.items()},
        }
    for name, loss in losses.items():
        paired_signal["held"].setdefault("logloss", {})[name] = float(loss.mean())
    paired_signal["held"]["delta_logloss_real_vs_shuffled"] = float((losses["real"] - losses["shuffled"]).mean())
    paired_signal["held"]["delta_logloss_real_vs_common"] = float((losses["real"] - losses["common"]).mean())
    # Every pair can share either buyer with another. Keep each connected
    # component of the buyer graph intact in the paired bootstrap.
    _, buyer_edges = np.unique(np.column_stack((uid[plus[held]], uid[minus[held]])), return_inverse=True)
    buyer_edges = buyer_edges.reshape(-1, 2)
    graph_size = int(buyer_edges.max()) + 1
    graph = coo_matrix((np.ones(len(buyer_edges)), buyer_edges.T), shape=(graph_size, graph_size))
    _, membership = connected_components(graph, directed=False)
    pair_cluster = membership[buyer_edges[:, 0]]
    paired_signal["held"]["pair_clusters"] = int(np.unique(pair_cluster).size)
    paired_signal["held"]["largest_pair_cluster"] = int(np.bincount(pair_cluster).max())
    for baseline in ("common", "shuffled"):
        delta = losses["real"] - losses[baseline]
        paired_signal["held"][f"delta_logloss_real_vs_{baseline}_ci95"] = (
            paired_bootstrap(delta, pair_cluster, count=3000)["ci95"])
    paired_signal["production_eligible_candidates"] = int(support.sum())
    paired_signal["coefficients"] = coef
    return paired_signal, tuple(np.asarray(coef[k][-len(TRAJECTORY):]) / timing_scale for k in ("real", "shuffled"))


def fit_offset(base, x, y, feed, train):
    st, n = components(feed[train])
    xf = np.ascontiguousarray(x[train])
    bf = base[train].astype(float)
    labels = y[train].astype(float) / np.repeat(np.add.reduceat(y[train], st), n)

    def objective(w):
        z = bf + xf @ w
        exponentials = np.exp(z - np.repeat(np.maximum.reduceat(z, st), n))
        probs = exponentials / np.repeat(np.add.reduceat(exponentials, st), n)
        return (-(labels @ np.log(probs.clip(1e-100))) / len(st) + .01 * (w @ w),
                xf.T @ (probs - labels) / len(st) + .02 * w)
    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def normalize(x, fit, support):
    m = x[fit & support].mean(0)
    s = x[fit & support].std(0).clip(.05)
    return np.where(support[:, None], (x - m) / s, 0.)


def rescue_deep(feed, items, y, rank, support, deep, branch_scores):
    start, size = components(feed)
    group = np.repeat(np.arange(len(size)), size)
    ordinal_depth = size[group] - rank
    eligible = support & (ordinal_depth >= 30)
    prior = ranked_metrics(rank, feed, items, y)[0]
    report = {}
    for name, signal in branch_scores.items():
        order = np.lexsort((items, -rank, -np.where(eligible, signal, -np.inf), feed))
        best = order[start]
        offered = eligible[best]
        positive = offered & (y[best] > 0)
        moves = {
            "force": best[offered],
            "oracle_only_positive_in_deep_feeds": best[positive & deep],
        }
        selected = {}
        for label, chosen in moves.items():
            altered = rank.copy()
            altered[chosen] = size[group[chosen]] + 1
            selected[label] = float((ranked_metrics(altered, feed, items, y)[0] - prior).mean())
        report[name] = {
            "proposed_feeds": int(offered.sum()),
            "proposed_deep_feeds": int((offered & deep).sum()),
            "positive_deep_proposals": int((positive & deep).sum()),
            "ndcg_delta": selected,
        }
    return report


def official(work, production_coefficients):
    raw, fit, _, base, receipt = baselines()
    anchor = base["choice_release"]
    d = pl.read_parquet(work / "measured1.parquet").sort("feed_id", "item_id")
    names = ["feed_id", "item_id", "timestamp", "user_id", "target"]
    assert d.select(names).cast(raw.select(names).schema).equals(raw.select(names))
    f, i, y, t, u = [raw[k].to_numpy() for k in (*names[:2], "target", "timestamp", "user_id")]
    st, n = components(f)
    users = np.where(u[st] > 0, u[st], -f[st].astype(np.int64))
    common, timings, support = matrix(d)
    # Include original item exposure frequency (from the same observation
    # bank where sampled) in all heads, while neighbor counts leave this ID out.
    popular = pl.read_parquet(work / "bank1.parquet").select("item_id", "category_id", "n")
    kw = ["item_id", "category_id"]
    exact = d.select(kw).join(popular, on=kw, validate="m:1", how="left", maintain_order="left")
    assert exact.select(kw).equals(d.select(kw))
    controls = np.column_stack((common, np.log1p(exact["n"].fill_null(0).to_numpy()),
                                d.select(f"f{k}" for k in range(1, 6)).fill_nan(0).to_numpy()))
    shared = normalize(controls, fit, support)
    p = np.concatenate([x[fit & support] for x in timings.values()])
    shift, denom = p.mean(0), p.std(0).clip(.05)
    center = {k: np.where(support[:, None], (x - shift) / denom, 0.) for k, x in timings.items()}
    models = {"support": shared, **{k: np.column_stack((shared, v)) for k, v in center.items()},
              **{f"native_{k}": (v * denom @ c)[:, None]
                 for (k, v), c in zip(center.items(), production_coefficients)}}
    scores = {"release": anchor.copy(), "public_predecessor": base["public_predecessor"]}
    coef = {}
    for name, x in models.items():
        w = fit_offset(anchor, x, y, f, fit)
        coef[name] = w.tolist()
        scores[name] = np.where(support, anchor + x @ w, anchor).astype(np.float32)
        np.testing.assert_array_equal(scores[name][~support], anchor[~support])
    for name, x in timings.items():
        native = models[f"native_{name}"][:, 0]
        scores[f"direct_native_{name}"] = native.astype(np.float32)

    bins = json.loads(BINS.read_text())["bins"]
    judge = official_scorer()
    masks = dict(early=(t > FIT_END) & (t <= TUNE_END), late=t > TUNE_END)
    waves = {}
    for wave, select in masks.items():
        # The actual scoring function is independent of the fast local replay.
        yy, ff, ii = y[select], f[select], i[select]
        row_ix = support[select]
        waves[wave] = summary = {"candidates": int(select.sum()), "coverage_rows": int(row_ix.sum()),
                                "coverage_positive": int((row_ix & (yy > 0)).sum()),
                                "all_positives": int(yy.sum()), "coverage_at_cos91": int(((d["near91_n"].to_numpy() > 0) & select).sum())}
        sample = d.filter(select).select("feed_id", "target")
        nd, top = {}, {}
        for name, z in scores.items():
            values = z[select].astype(np.float32)
            nd[name], top[name] = ranked_metrics(values, ff, ii, yy)
            checked = judge(sample.with_columns(pl.Series("score", values)))
            np.testing.assert_allclose(nd[name].mean(), checked["ndcg"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(nd["release"].mean(),
            receipt["waves"][wave]["metrics"]["add_personal_vs_intrinsic"]["ndcg"], rtol=0, atol=1e-12)
        summary["ndcg"] = {k: float(v.mean()) for k, v in nd.items()}
        start, sizes = components(ff)
        half_users = users[select[st]]
        release_rank = ordinal(ff, ii, anchor[select])
        feed_group = np.repeat(np.arange(len(sizes)), sizes)
        row_ranks = sizes[feed_group] - release_rank
        nearest_positive = np.minimum.reduceat(np.where(yy > 0, row_ranks, 10000), start)
        deep = nearest_positive >= 30
        summary.update(feeds=len(sizes), deep_feeds=int(deep.sum()),
                       deep_feeds_with_at_least_one_positive_supported=int((deep & (np.add.reduceat(row_ix & (yy > 0), start) > 0)).sum()))
        # Flag deep feeds only in this analysis. The deployed score shifts qualifying candidates
        # everywhere without reading any actual label.
        oracle_rank = release_rank.copy()
        closest_support = np.minimum.reduceat(np.where(row_ix & (yy > 0), row_ranks, 10000), start)
        deep_eligible = deep & (closest_support < 10000)
        oracle_rank[row_ix & (yy > 0) & (row_ranks == closest_support[feed_group]) & deep_eligible[feed_group]] += sizes.max()
        oracle, _ = ranked_metrics(oracle_rank, ff, ii, yy)
        summary["oracle_deep_covered_first_positive_to_top_vs_release"] = float((oracle - nd["release"]).mean())
        summary["one_proposal_from_position31plus"] = rescue_deep(
            ff, ii, yy, release_rank, row_ix, deep, {
                "release": anchor[select],
                **{f"native_{k}": scores[f"direct_native_{k}"][select] for k in timings},
                **{k: center[k][select] @ np.asarray(coef[k][-len(TRAJECTORY):]) for k in timings},
            },
        )
        summary["contrasts"] = {}
        for name, ref in [
            ("support", "release"), ("real", "release"), ("real", "support"),
            ("real", "shuffled"), ("native_real", "release"), ("native_real", "native_shuffled"),
            ("direct_native_real", "direct_native_shuffled"),
        ]:
            delta = nd[name]-nd[ref]
            p1, p0 = yy[top[name]] > 0, yy[top[ref]] > 0
            contrasts = paired_bootstrap(delta, half_users, count=3000)
            summary["contrasts"][f"{name}_vs_{ref}"] = {
                **contrasts,
                "delta_public_length_weights": transfer(delta, sizes, bins),
                "deep_contribution_to_delta": float(np.where(deep, delta, 0.).mean()),
                "top1_fixed": int((p1 & ~p0).sum()), "top1_lost": int((~p1 & p0).sum()),
                "top1_fixed_on_31plus": int((p1 & ~p0 & deep).sum()),
            }
        print(wave, summary["ndcg"], summary["oracle_deep_covered_first_positive_to_top_vs_release"], flush=True)
    return {"fit_feeds": int(np.unique(f[fit]).size), "fit_candidates": int(fit.sum()), "coefficients": coef,
            "waves": waves}


def main():
    pro, coef = production(WORK / "measured0.parquet")
    print("production matched", pro["held"], flush=True)
    raw = {n: json.loads((WORK / (n + ".json")).read_text())
           for n in ("source", "retrieval0", "retrieval1")}
    result = {**raw, "production": pro, "official": official(WORK, coef)}
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
