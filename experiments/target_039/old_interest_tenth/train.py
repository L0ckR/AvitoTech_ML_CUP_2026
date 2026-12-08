"""Learn which old-interest candidate gets the single fixed rank-ten promotion."""

import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import logit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.learner.fit import KEYS, OOF
from experiments.target_039.old_interest_duel.inputs import CHRON_FEATURES, DENSE, MODELS, RAW
from experiments.target_039.old_interest_tenth.features import CANDIDATES, FEATURES, WORK

PENALTIES = (.02, .10)
ROUNDS = (0, 16, 48)
TREE_PARAMS = dict(num_leaves=7, learning_rate=.04, min_data_in_leaf=120,
                   min_sum_hessian_in_leaf=5, lambda_l2=15, max_bin=63, verbosity=-1,
                   seed=20261120, deterministic=True, force_col_wise=True, num_threads=4)


def bounds(frame):
    _, starts, sizes = np.unique(frame["feed_id"].to_numpy(), return_index=True, return_counts=True)
    return starts, sizes, np.repeat(np.arange(len(starts)), sizes)


def design(frame, full):
    """Inputs depend on the contestants and pre-impression history, without the identity of rank ten."""
    n = frame["feed_size"].to_numpy()
    q = (frame["r02"].to_numpy().astype(float) - .5) / n
    data = {"r02": logit(q)}
    for name in MODELS:
        pct = frame[name + "_rank"].to_numpy().astype(np.float64)
        data[name + "_rank_logit"] = logit(np.clip(pct - .5 / n, 1e-6, 1 - 1e-6))
        data[name + "_robust"] = frame[name + "_robust"].to_numpy()
    columns = [*RAW, *(c for c in DENSE if c not in ("history_vector_count", "history_32_max", "history_256_max")),
               "old_max", "recent_max", "old_n85", "old_n80"]
    if full:
        columns += [*("true_" + c for c in CHRON_FEATURES), *FEATURES]
    for name in columns:
        values = frame[name].to_numpy().astype(np.float64)
        if name in ("history_category_id_count", "feed_category_count", "slate_cos_support_85", "old_n85", "old_n80",
                    "true_last85", "true_span85", "true_gap85", "true_latest_bout85"):
            values = np.log1p(np.maximum(0, values))
        data[name] = values
    # Within-contest category share is known even for one-off listings.
    cat_n = frame.select(pl.len().over("feed_id", "category_id").alias("n"))["n"].to_numpy()
    sizes = bounds(frame)[1]
    data["relative_category_share"] = cat_n / np.repeat(sizes, sizes)
    x = np.column_stack(tuple(data.values()))
    if not np.isfinite(x).all():
        raise ValueError("Invalid contest feature")
    return x, list(data)


class Pools:
    def __init__(self, frame, full):
        self.frame = frame
        self.starts, self.sizes, self.group = bounds(frame)
        self.raw, self.names = design(frame, full)
        self.category = frame["category_id"].to_numpy().astype(np.int32)
        self.labels = frame["target"].to_numpy()

    def mass(self):
        positives = np.add.reduceat(self.labels, self.starts)
        if not (np.isin(self.labels, (0, 1)).all() and np.all((positives > 0) & (positives < self.sizes))):
            raise ValueError("Only mixed, labelled training pools are informative")
        return self.labels / positives[self.group]

    def moments(self):
        mean = self.raw.mean(axis=0)
        pool_mean = np.add.reduceat(self.raw, self.starts, axis=0) / self.sizes[:, None]
        pool_var = np.add.reduceat((self.raw - pool_mean[self.group]) ** 2, self.starts, axis=0) / self.sizes[:, None]
        scale = np.sqrt(pool_var.mean(axis=0)).clip(min=.04)
        return mean, scale

    def normalized(self, mean, scale):
        x = np.clip((self.raw - mean) / scale, -6., 6.)
        x[:, 0] = self.raw[:, 0]
        return np.ascontiguousarray(x)

    def softmax(self, score):
        centered = score - np.maximum.reduceat(score, self.starts)[self.group]
        denom = np.add.reduceat(np.exp(centered), self.starts)
        log_probs = centered - np.log(denom)[self.group]
        return log_probs, np.exp(log_probs)

    def choice_loss(self, score):
        log_probs = self.softmax(score)[0]
        return -np.add.reduceat(self.mass() * log_probs, self.starts)

    def choose(self, score):
        best = np.maximum.reduceat(score, self.starts)
        # The input is sorted by feed, then the original r02 position, then item.
        idx = np.flatnonzero(score == best[self.group])
        return idx[np.r_[True, np.diff(self.group[idx]) != 0]]


def fit_scores(train, dest, penalty, steps):
    transform = train.moments()
    x, z = (pool.normalized(*transform) for pool in (train, dest))
    mass = train.mass()
    n = len(train.starts)
    l2 = np.full(x.shape[1], penalty)
    l2[0] = 0.

    def loss(coef):
        log_prob, prob = train.softmax(x @ coef)
        value = -np.dot(mass, log_prob) / n + .5 * np.dot(l2 * coef, coef)
        grad = x.T @ (prob - mass) / n + l2 * coef
        return value, grad

    init = np.zeros(x.shape[1])
    init[0] = .4
    opt = minimize(loss, init, method="L-BFGS-B", jac=True, bounds=[(0., 4.)]+[(None, None)]*(len(init)-1),
                   options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 240})
    if not opt.success:
        raise RuntimeError(opt.message)
    base, target = x @ opt.x, z @ opt.x
    output = {0: target}
    if max(steps):
        def objective(increment, _):
            p = train.softmax(base + increment)[1]
            return p - mass, np.maximum(p * (1. - p), 1e-7)

        # The tree additionally sees the released categorical ID. Its residual is
        # optimized against the same full challenger pool as the linear anchor.
        raw = np.column_stack((train.raw, train.category))
        test = np.column_stack((dest.raw, dest.category))
        lset = lgb.Dataset(raw, label=train.labels, group=train.sizes, categorical_feature=[raw.shape[1]-1])
        model = lgb.train({**TREE_PARAMS, "objective": objective}, lset, num_boost_round=max(steps))
        for s in steps:
            if s:
                output[s] = target + model.predict(test, num_iteration=s, num_threads=4)
    return output, dict(zip(train.names, opt.x, strict=True))


def train_arm(data, held, full):
    train = Pools(data, full)
    fold = data["fold"].to_numpy()[train.starts]
    estimated = {(penalty, step): np.full(len(fold), np.nan) for penalty in PENALTIES for step in ROUNDS}
    correct = {k: np.full(len(fold), -1, int) for k in estimated}
    for f in (0, 1, 2):
        a, b = Pools(data.filter(pl.col("fold") != f), full), Pools(data.filter(pl.col("fold") == f), full)
        for penalty in PENALTIES:
            scored, _ = fit_scores(a, b, penalty, ROUNDS)
            for step in ROUNDS:
                key = (penalty, step)
                estimated[key][fold == f] = b.choice_loss(scored[step])
                correct[key][fold == f] = b.labels[b.choose(scored[step])]
    if not all(np.isfinite(values).all() for values in estimated.values()):
        raise ValueError("Incomplete out-of-fold evaluation")
    best = min(estimated, key=lambda k: (estimated[k].mean(), k[1], -k[0]))
    target = Pools(held, full)
    scored, coefficients = fit_scores(train, target, best[0], [best[1]])
    selected = target.choose(scored[best[1]])
    report = {
        "oof_grid": [{"ridge": k[0], "boost_rounds": k[1], "mean_logloss": float(v.mean()),
                      "positive_winners": int(correct[k].sum())} for k, v in estimated.items()],
        "selected_penalty": best[0], "selected_rounds": best[1],
        "linear_coefficients_standardized": coefficients,
    }
    return held[selected].select("feed_id", "item_id"), report


def main():
    if digest(CANDIDATES) != json.loads((HERE.parent / "old_interest_duel/inputs.json").read_text())["candidates_sha256"]:
        raise ValueError("Wrong blinded candidate table")
    raw = pl.scan_parquet(CANDIDATES)
    roster = raw.filter(pl.col("wave") > 0).select("feed_id").unique().sort("feed_id").collect()
    pools = raw.filter((pl.col("rank") > 10) & pl.col("raw_old_only")).collect()
    features = pl.read_parquet(WORK / "features.parquet").with_columns(pl.col(KEYS).cast(pl.Int64))
    pools = pools.with_columns(pl.col(KEYS).cast(pl.Int64))
    if not pools.select(KEYS).sort(KEYS).equals(features.select(KEYS).sort(KEYS)):
        raise ValueError("Different contender keys")
    pools = pools.join(features, on=KEYS, validate="1:1").sort("feed_id", "rank", "item_id")
    fit, held = (pools.filter(pl.col("wave") == 0), pools.filter(pl.col("wave") > 0))
    if len(roster) != 6880 or not (held["target"] == -1).all():
        raise ValueError("Held labels must be blinded and the original roster complete")
    data = fit.with_columns(pl.col("target").sum().over("feed_id").alias("npos"),
                            pl.len().over("feed_id").alias("n")).filter((pl.col("npos") > 0) & (pl.col("npos") < pl.col("n")))
    fold = pl.read_parquet(OOF / "folds.parquet").with_columns(pl.col("feed_id").cast(pl.Int64))
    if fold.group_by("user_group").agg(pl.col("fold").n_unique())["fold"].max() != 1:
        raise ValueError("Shared user across inner folds")
    data = data.join(fold.select("feed_id", "fold"), on="feed_id", validate="m:1", maintain_order="left")
    if data["feed_id"].n_unique() != 1239 or data["target"].sum() != 1548:
        raise ValueError("Incorrect training universe")
    report = {"fit_pools": fit["feed_id"].n_unique(), "fit_candidate_rows": len(fit),
              "fit_mixed_pools": data["feed_id"].n_unique(), "mixed_rows": len(data),
              "mixed_positives": int(data["target"].sum()), "arms": {},
              "candidates_sha256": digest(CANDIDATES), "features_sha256": digest(WORK / "features.parquet")}
    choices = roster.with_columns(pl.col("feed_id").cast(pl.Int64))
    for name, full in (("model", True), ("orderfree", False)):
        winners, report["arms"][name] = train_arm(data, held, full)
        choices = choices.join(winners.rename({"item_id": name+"_id"}), on="feed_id", how="left", validate="1:1")
        print(name, "selected option", report["arms"][name]["selected_penalty"], report["arms"][name]["selected_rounds"], flush=True)
    production = held.sort("feed_id", "production_rank", "rank", descending=[False, True, False]).group_by("feed_id").first()
    choices = choices.join(production.select("feed_id", pl.col("item_id").alias("production_id")),
                           on="feed_id", how="left", validate="1:1").fill_null(-1).sort("feed_id")
    dest = WORK / "choices.parquet"
    tmp = dest.with_suffix(".partial")
    choices.write_parquet(tmp, compression="zstd")
    tmp.replace(dest)
    report["choices_sha256"] = digest(dest)
    (HERE / "training.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
