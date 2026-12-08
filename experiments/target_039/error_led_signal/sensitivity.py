"""Conditional residual for the single fit-selected error group, adjusting for position inside each block."""

from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl
from scipy.optimize import brentq, isotonic_regression
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from experiments.target_039.error_led_signal.audit import FIT_END, TUNE_END, load, masks
from experiments.neural_fulltrain_20261117.compare import paired_bootstrap

WINNER = "semantic_neighbor_only_beyond_32_085"
LENGTH_EDGES = [11, 21, 51, 120, 250]


def propensity(pos, length_bin, label, donor, dest):
    out = np.empty(dest.sum())
    rank_grid = np.arange(1, pos.max() + 1)
    for l in np.unique(length_bin[dest]):
        mask = donor & (length_bin == l)
        count = np.bincount(pos[mask], minlength=len(rank_grid)+1)[1:]
        clicks = np.bincount(pos[mask], weights=label[mask], minlength=len(rank_grid)+1)[1:]
        exist = count > 0
        if not exist.any():
            raise ValueError("No external rank curve for a feed-size group")
        # Monotone pooled binomial mean by exact position within comparable-length feeds.
        fitted = isotonic_regression(clicks[exist] / count[exist], weights=count[exist], increasing=False).x
        query = length_bin[dest] == l
        out[query] = np.clip(np.interp(pos[dest][query], rank_grid[exist], fitted), 0.0001, 0.8)
    return out


def distribution(frame, prob, selected):
    feed = frame["feed_id"].to_numpy()
    ids, first, feed_ix = np.unique(feed, return_index=True, return_inverse=True)
    size = frame["feed_size"].to_numpy()
    pos = (size + 1 - frame["r02"].to_numpy()).astype(int)
    y = frame["target"].to_numpy().astype(int)
    # Membership is a function of feed and r02 position alone.
    bands, inverse = np.unique(np.column_stack((feed_ix, (pos - 1) // 5)), axis=0, return_inverse=True)
    slot = (pos - 1) % 5
    if np.unique(inverse * 5 + slot).size != len(pos):
        raise ValueError("Duplicate position within feed and band")
    odds = np.zeros((len(bands), 5))
    hits = np.zeros_like(odds, dtype=int)
    odds[inverse, slot] = prob / (1 - prob)
    hits[inverse, slot] = selected
    count = np.bincount(inverse, weights=y, minlength=len(bands)).astype(int)
    observed = np.bincount(inverse, weights=y*selected, minlength=len(bands)).astype(int)
    eligible = (bands[:, 1] >= 2) & (count > 0)
    odds, hits, count, observed = (x[eligible] for x in [odds, hits, count, observed])
    pmf = np.zeros((len(count), 6))
    # The null conditions on the exact number of observed positives in each
    # feed and block. Inclusion probability of a set is proportional to its product of odds.
    for n in np.unique(count):
        rows = np.flatnonzero(count == n)
        for subset in combinations(range(5), int(n)):
            cols = list(subset)
            mass = odds[rows][:, cols].prod(axis=1)
            k = hits[rows][:, cols].sum(axis=1)
            pmf[rows, k] += mass
    pmf /= pmf.sum(axis=1, keepdims=True)
    assert np.isfinite(pmf).all()
    users = frame["user_id"].to_numpy()[first]
    return (pmf, observed, bands[eligible, 0], len(ids),
            np.where(users > 0, users, -ids.astype(np.int64) - 1))


def conditional(f, prob):
    mask = masks(f)[WINNER]
    pmf, observed, group, nfeeds, users = distribution(f, prob, mask)
    values = np.arange(6)

    def mean_var(beta):
        weighted = pmf * np.exp(beta * values)[None, :]
        weighted /= weighted.sum(axis=1, keepdims=True)
        mean = weighted @ values
        return mean, np.sum(weighted * (values[None, :] - mean[:, None])**2, axis=1)

    null = mean_var(0)[0]
    feed_resid = np.bincount(group, weights=observed-null, minlength=nfeeds)
    sampling = paired_bootstrap(feed_resid, users)
    distinct = np.unique(users, return_inverse=True)[1]
    cluster_size = np.bincount(distinct)
    def cluster_se(item):
        centered = np.bincount(distinct, weights=item) - item.mean() * cluster_size
        return np.linalg.norm(centered) * np.sqrt(len(centered) / (len(centered)-1))

    beta = brentq(lambda b: (observed - mean_var(b)[0]).sum(), -10, 10)
    mean, variance = mean_var(beta)
    robust_se = cluster_se(np.bincount(group, weights=observed - mean, minlength=nfeeds)) / variance.sum()
    z = feed_resid.sum() / cluster_se(feed_resid)
    return {"observed": int(observed.sum()), "expected": float(null.sum()), "excess": float(feed_resid.sum()),
            "excess_95ci_user_bootstrap": [float(v*nfeeds) for v in sampling["ci95"]],
            "two_sided_cluster_score_p": float(2*norm.sf(abs(z))),
            "conditional_odds_ratio": float(np.exp(beta)),
            "or_95ci_cluster_sandwich": np.exp(beta + np.array([-1, 1]) * 1.96 * robust_se).tolist(),
            "informative_blocks": int((variance > 1e-10).sum()), "feeds": nfeeds}


def main():
    if json.loads((HERE / "audit.json").read_text())["fit_shortlist"][0] != WINNER:
        raise ValueError("This check is reserved for the previously selected group")
    f = load()
    size = f["feed_size"].to_numpy()
    pos = (size + 1 - f["r02"].to_numpy()).astype(int)
    time = f["timestamp"].to_numpy()
    fit = time <= FIT_END
    folds = f.select(pl.when(pl.col("user_id") > 0).then(pl.col("user_id").cast(pl.Int64))
                     .otherwise(-pl.col("feed_id").cast(pl.Int64)-1).hash(seed=739).mod(5)).to_series().to_numpy()
    length_bin = np.digitize(size, LENGTH_EDGES)
    y = f["target"].to_numpy()
    prob = np.zeros(len(f))
    for k in np.unique(folds[fit]):
        donor = fit & (folds != k)
        dest = fit & (folds == k)
        prob[dest] = propensity(pos, length_bin, y, donor, dest)
    prob[~fit] = propensity(pos, length_bin, y, fit, ~fit)
    reports = {}
    for name, wave in (("fit", fit), ("early", (~fit) & (time <= TUNE_END)), ("late", time > TUNE_END)):
        frame = f.filter(wave)
        flat = conditional(frame, np.full(wave.sum(), .05))
        adjusted = conditional(frame, prob[wave])
        original = json.loads((HERE / "audit.json").read_text())["waves"][name]["segments"][WINNER]
        np.testing.assert_allclose(flat["expected"], original["expected_deep_positives"], rtol=0, atol=1e-8)
        reports[name] = {"exchangeable_positions": flat, "adjusted_for_exact_position": adjusted}
        print(name, adjusted, flush=True)
    report = {"strata": "same feed and same band of five positions, rank > 10, with observed number of positives fixed",
              "nuisance": "empirical monotone CTR by exact rank and feed-size class, 5-fold by user on fit, trained only on fit for the two held waves",
              "size_class_lower_edges": LENGTH_EDGES, "selected_group": WINNER, "multiplicity": "single fit-selected group; p values are descriptive for historical wave reuse",
              "test": "conditional score at log odds ratio zero, user-cluster SE; conditional OR from exact set likelihood and cluster sandwich",
              "excess_interval": "5000 paired user-cluster bootstrap draws, rank nuisance fixed", "waves": reports}
    (HERE / "sensitivity.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
