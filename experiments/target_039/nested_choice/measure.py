"""Nested choice with semantic substitutes and matched within-slate placebo nests."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl
from scipy.optimize import check_grad, minimize
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.target_039.new_signal.positive_regimes import (
    FIT_END, KEYS, R02, TUNE_END, design, load_frame, ordinal,
    per_feed_ndcg, score_frame, standardize,
)
from experiments.target_039.retrieval.measure import VAL, item_vectors, load_vectors, paired_statistics

INDEX = "item_id__embedding_idx"
MIN_COSINE = 0.72
MAX_COMPACT_SIZE = 8
SEED = 66466
RIDGE = 0.01


def start(sizes):
    return np.r_[0, sizes.cumsum()[:-1]]


def raw_vectors(frame):
    fields = ["item_id", INDEX, "target", "category_id"]
    raw = (pl.scan_parquet(sorted((VAL / "impressions").glob("*.parquet")))
           .select("feed_id", *fields).explode(fields).sort(KEYS).collect())
    labels = [*KEYS, "target", "category_id"]
    if not raw.select(labels).equals(frame.select(labels)):
        raise ValueError("Candidate features and raw vector keys differ")
    return item_vectors(raw[INDEX].to_numpy(), raw["item_id"].to_numpy(), load_vectors(VAL))


def compact_groups(adjacency, cosine):
    """Assign each group to one anchor selected from the remaining dense regions."""
    left = np.ones(len(adjacency), bool)
    count = adjacency.sum(1).astype(np.int32)
    groups = np.empty(len(adjacency), np.int32)
    next_group = 0
    while np.any(left):
        anchor = int(np.argmax(np.where(left, count, -1)))
        other = np.flatnonzero(left & adjacency[anchor])
        other = other[other != anchor]
        best = np.argsort(-cosine[anchor, other], kind="stable")[:MAX_COMPACT_SIZE - 1]
        members = np.r_[anchor, other[best]]
        groups[members] = next_group
        left[members] = False
        count -= adjacency[:, members].sum(1).astype(np.int32)
        next_group += 1
    return next_group, groups


def semantic_groups(frame, data, vectors, method):
    category = frame["category_id"].to_numpy()
    rank = (data["exact_r02"] - 0.5) / data["groups"][data["row_group"]]
    bins = np.digitize(rank, [.25, .5, .75])
    true = np.empty(len(frame), np.int32)
    placebo = np.empty_like(true)
    group_count = np.empty(len(data["groups"]), np.int32)
    stats = np.zeros((len(group_count), 8), np.float64)
    rng = np.random.default_rng(SEED)
    offset = 0
    for idx, (a, n) in enumerate(zip(data["starts"], data["groups"], strict=True)):
        rows = slice(a, a+n)
        x = vectors[rows]
        cat = category[rows]
        cos = x @ x.T
        adjacent = (cos >= MIN_COSINE) & (cat[:, None] == cat[None, :])
        if method == "compact":
            k, group = compact_groups(adjacent, cos)
        else:
            k, group = connected_components(adjacent, directed=False)
        shuffled = group.copy()
        strata = bins[rows] + 4 * cat
        for value in np.unique(strata):
            take = np.flatnonzero(strata == value)
            shuffled[take] = shuffled[rng.permutation(take)]
        size = np.bincount(group)
        for key in np.unique(strata):
            use = strata == key
            if not np.array_equal(np.sort(group[use]), np.sort(shuffled[use])):
                raise ValueError("Slate/category/baseline-rank balance changed")
        grouped_rank = np.bincount(group, minlength=k)
        if not np.array_equal(grouped_rank, np.bincount(shuffled, minlength=k)):
            raise ValueError("Nest sizes changed")
        i, j = np.triu_indices(n, 1)
        r, p = group[i] == group[j], shuffled[i] == shuffled[j]
        y = data["candidate_labels"][rows].astype(bool)
        multiplicity = (size[group] >= 2)
        stats[idx] = (multiplicity.sum(), y[multiplicity].sum(), r.sum(),
                      cos[i[r], j[r]].sum(), cos[i[p], j[p]].sum(),
                      (r != p).sum(), np.count_nonzero(r & y[i] & y[j]), np.count_nonzero(p & y[i] & y[j]))
        true[rows], placebo[rows], group_count[idx] = offset + group, offset + shuffled, k
        offset += k
    return true, placebo, group_count, stats


class Nests:
    def __init__(self, ids, feed_sizes, group_counts, target=None):
        self.ids = ids
        self.gsize = int(group_counts.sum())
        self.group_feed = np.repeat(np.arange(len(group_counts)), group_counts)
        self.group_starts = start(group_counts)
        self.slate = np.repeat(np.arange(len(feed_sizes)), feed_sizes)
        self.order = np.argsort(ids, kind="stable")
        self.sorted_start = start(np.bincount(ids, minlength=self.gsize))
        if target is not None:
            self.group_target = np.bincount(ids, weights=target, minlength=self.gsize)
        if not np.array_equal(self.group_feed[ids], self.slate):
            raise ValueError("Nest assignments crossed feeds")

    def probabilities(self, utility, coefficient):
        ids = self.ids
        scaled = utility / coefficient
        maximum = np.maximum.reduceat(scaled[self.order], self.sorted_start)
        exp_item = np.exp(scaled - maximum[ids])
        total_item = np.bincount(ids, weights=exp_item, minlength=self.gsize)
        inner = exp_item / total_item[ids]
        log_partition = maximum + np.log(total_item)
        inclusive = coefficient * log_partition
        maximum_g = np.maximum.reduceat(inclusive, self.group_starts)
        exp_group = np.exp(inclusive - maximum_g[self.group_feed])
        total_group = np.add.reduceat(exp_group, self.group_starts)
        outer = exp_group / total_group[self.group_feed]
        log_group = inclusive - (maximum_g + np.log(total_group))[self.group_feed]
        return log_group[ids] + scaled - log_partition[ids], inner, outer, log_partition

    def objective(self, anchor, x, target, learn_scale):
        n = len(self.group_starts)
        ids = self.ids

        def derivatives(value):
            if learn_scale:
                weights, coefficient = value[:-1], value[-1]
            else:
                weights, coefficient = value, 1.0
            utility = anchor + x @ weights
            log_prob, inner, outer, log_partition = self.probabilities(utility, coefficient)
            outer_error = outer - self.group_target
            d_u = inner * outer_error[ids] + (inner * self.group_target[ids] - target) / coefficient
            loss = -(target @ log_prob) / n + 0.5 * RIDGE * (weights @ weights)
            grad = x.T @ (d_u / n) + RIDGE * weights
            if learn_scale:
                conditional_mean = np.bincount(ids, weights=inner * utility, minlength=self.gsize)
                d_inclusive = log_partition - conditional_mean / coefficient
                scale_gradient = (outer_error @ d_inclusive
                    + target @ (utility - conditional_mean[ids]) / (coefficient**2)) / n
                loss += 0.5 * RIDGE * (coefficient - 1)**2
                grad = np.r_[grad, scale_gradient + RIDGE * (coefficient - 1)]
            return loss, grad

        return derivatives


def check_objective():
    groups = np.array([0, 0, 1, 2, 3, 3], dtype=np.int32)
    size = np.array([3, 3])
    count = np.array([2, 2])
    y = np.array([0.5, 0, 0.5, 0, 1.0, 0])
    x = np.zeros((6, 2))
    x[:, 0] = np.linspace(-1, 1, 6)
    x[:, 1] = [0.2, -0.1, 0.3, 0.15, 0.5, 0.8]
    u = x[:, 0] + 0.2*x[:, 1]
    nest = Nests(groups, size, count, y)
    p = np.exp(nest.probabilities(u, 1)[0])
    expected = np.exp(u) / np.repeat(np.add.reduceat(np.exp(u), start(size)), size)
    np.testing.assert_allclose(p, expected, atol=1e-12, rtol=0)
    fun = nest.objective(u, x, y, True)
    test = np.array([.2, -0.13, .79])
    err = check_grad(lambda a: fun(a)[0], lambda a: fun(a)[1], test)
    if err > 1e-6:
        raise ValueError(f"Nested loss gradient fails reference: {err}")
    return float(err)


def experiment(frame, data, groups, placebo, counts, feed_stats):
    fit_feed = data["times"] <= FIT_END
    fit = fit_feed[data["row_group"]]
    label = data["candidate_labels"]
    n = data["groups"]
    y = label[fit] / np.repeat(np.add.reduceat(label[fit], start(n[fit_feed])), n[fit_feed])
    anchor = data["anchor"]
    x = standardize(np.column_stack((data["matrix"], anchor)), fit).astype(np.float64)
    xfit, xheld = np.ascontiguousarray(x[fit]), np.ascontiguousarray(x[~fit])
    keys = tuple(k[~fit] for k in data["keys"])
    reference = score_frame(R02 / "ensemble-validation.parquet", frame.filter(~fit)).to_numpy()
    np.testing.assert_array_equal(reference, data["exact_r02"][~fit])
    grades = {"r02": per_feed_ndcg(keys[0], label[~fit], reference)[1]}
    final = {}
    gfit = np.repeat(fit_feed, counts)
    # Feeds are sorted by identifier, so train and held-out nests must be renumbered independently.
    gid = {True: np.cumsum(gfit) - 1, False: np.cumsum(~gfit) - 1}
    held_mass = label[~fit] / np.repeat(np.add.reduceat(label[~fit], start(n[~fit_feed])), n[~fit_feed])
    logprob_by_arm = {}
    control_weights = np.zeros(x.shape[1])
    for name, index, learn in (
        ("listnet", groups, False), ("nested", groups, True), ("placebo", placebo, True),
    ):
        train_nests = Nests(gid[True][index[fit]], n[fit_feed], counts[fit_feed], y)
        held_nests = Nests(gid[False][index[~fit]], n[~fit_feed], counts[~fit_feed])
        objective = train_nests.objective(anchor[fit], xfit, y, learn)
        init = control_weights
        bounds = None
        if learn:
            init = np.r_[init, 1.0]
            bounds = [(None, None)] * x.shape[1] + [(0.35, 1.0)]
        trained = minimize(objective, init, jac=True, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": 180, "ftol": 1e-9, "gtol": 1e-6})
        if not trained.success:
            raise ValueError(f"Nested objective did not converge for {name}: {trained.message}")
        coefs = trained.x[:-1] if learn else trained.x
        if not learn:
            control_weights = coefs
        coefficient = float(trained.x[-1]) if learn else 1.0
        utility = anchor[~fit] + xheld @ coefs
        log_prob = held_nests.probabilities(utility, coefficient)[0]
        ranks = ordinal(*keys, log_prob)
        grades[name] = per_feed_ndcg(keys[0], label[~fit], ranks)[1]
        logprob_by_arm[name] = -np.add.reduceat(held_mass * log_prob, start(n[~fit_feed]))
        final[name] = {"scale": coefficient, "fit_loss": float(trained.fun), "steps": trained.nit}
        print(name, final[name], flush=True)

    early = data["times"][~fit_feed] <= TUNE_END
    held_sizes = n[~fit_feed]
    held_stats = feed_stats[~fit_feed]
    users = data["users"][~fit_feed]
    report = {}
    for name, take in (("early", early), ("late", ~early)):
        seen, pos, pairs, true_cos, fake_cos, changed, true_pp, fake_pp = held_stats[take].sum(0)
        short = take & (held_sizes <= 50)
        compare = {}
        for weak in ("listnet", "placebo", "r02"):
            d = grades["nested"] - grades[weak]
            compare[weak] = {
                "all": paired_statistics(d[take], users[take]),
                "short_delta": float(d[short].mean()),
                "order_oracle": float(np.maximum(d, 0)[take].mean()),
            }
        report[name] = {
            "feeds": int(take.sum()), "short_feeds": int(short.sum()), "rows": int(held_sizes[take].sum()),
            "grouped_rows": int(seen), "grouped_positives": int(pos),
            "within_nest_pairs": int(pairs), "changed_pairs_fraction": float(changed / (2*pairs)),
            "real_mean_cosine": float(true_cos / pairs), "placebo_mean_cosine": float(fake_cos / pairs),
            "positive_positive_pairs_real": int(true_pp), "positive_positive_pairs_placebo": int(fake_pp),
            "ndcg": {arm: float(v[take].mean()) for arm, v in grades.items()},
            "predictive_listnet": {arm: float(v[take].mean()) for arm, v in logprob_by_arm.items()},
            "comparisons": compare,
        }
    return final, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--geometry", choices=["connected", "compact"], default="connected")
    args = parser.parse_args()
    err = check_objective()
    frame, known = load_frame()
    data = design(frame, known)
    vectors = raw_vectors(frame)
    true, placebo, counts, stats = semantic_groups(frame, data, vectors, args.geometry)
    del vectors
    print(json.dumps({"nest_count": int(counts.sum()), "rows_in_nonsingleton": int(stats[:, 0].sum())}), flush=True)
    models, held = experiment(frame, data, true, placebo, counts, stats)
    summary = {"gradient_error": err, "parameters": models, "slices": held}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
