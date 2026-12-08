"""Learn a whole-slate correction for directed shopping-state transitions."""
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from experiments.neural_fulltrain_20261117.compare import digest, ordinal, per_feed_ndcg
from experiments.target_039.learner.fit import OOF
from experiments.target_039.old_interest_tenth.features import CANDIDATES

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-intent-switch")
KEYS = ["feed_id", "item_id"]
ARMS = {"history": None, "reverse": "reverse", "signal": "true"}
RIDGE = 0.01


def join_rows():
    columns = KEYS + ["wave", "user_id", "target", "rank", "feed_size"]
    base = pl.read_parquet(CANDIDATES, columns=columns)
    features = pl.read_parquet(WORK / "features.parquet").with_columns(pl.col(KEYS).cast(pl.Int64))
    frame = base.join(features, on=KEYS, how="left", validate="1:1").sort(KEYS)
    if frame.null_count().to_numpy().any() or frame.height != base.height:
        raise ValueError("Missing signal on fixed candidate roster")
    fit = frame.filter(pl.col("wave") == 0)
    held = frame.filter(pl.col("wave") > 0)
    if (len(fit), len(held), fit["feed_id"].n_unique(), held["feed_id"].n_unique()) != (726714,662210,7533,6880):
        raise ValueError("Unexpected time split")
    if not fit["target"].is_in([0,1]).all() or not (held["target"] == -1).all():
        raise ValueError("Incorrect masking in candidate archive")
    fit_users = set(fit.filter(pl.col("user_id") > 0)["user_id"])
    if fit_users.intersection(held.filter(pl.col("user_id") > 0)["user_id"]):
        raise ValueError("Train and evaluation users overlap")
    folds = pl.read_parquet(OOF / "folds.parquet").with_columns(pl.col("feed_id").cast(pl.Int64))
    if folds.group_by("user_group").agg(pl.col("fold").n_unique())["fold"].max() != 1:
        raise ValueError("Fold cuts through a user")
    fit = fit.join(folds.select("feed_id", "fold"), on="feed_id", how="left", validate="m:1", maintain_order="left")
    if fit["fold"].null_count() or set(fit["fold"]) != {0,1,2}:
        raise ValueError("Missing fit folds")
    return fit, held


def baseline_features(frame):
    rank = frame["rank"].to_numpy().astype(float)
    size = frame["feed_size"].to_numpy().astype(float)
    return np.column_stack([-np.log(rank), -rank / size, np.log((size + 1 - rank) / size)])


def signal_features(frame, prefix):
    recent = frame["recent_share"].to_numpy()
    same = frame["last_same"].to_numpy().astype(bool)
    active = frame["available"].to_numpy().astype(bool)
    prior = frame["node_logprior"].to_numpy()
    values = [np.log1p(16. * recent), same.astype(float), prior]
    names = ["recent_share_log1p16", "last_same", "log_node_prior"]
    if prefix:
        next_lift = (frame[prefix + "_next"].to_numpy() - prior).clip(-8., 8.)
        switch_lift = np.where(same, 0., frame[prefix + "_switch"].to_numpy() - prior).clip(-8., 8.)
        values += [next_lift, np.maximum(next_lift, 0.), switch_lift]
        names += ["next_log_lift", "positive_next_log_lift", "switch_destination_log_lift"]
    data = np.column_stack(values).astype(np.float64)
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite source feature")
    return data, active, names


def fit_loss(x, offset, frame, ridge, bounds=None):
    _, starts, groups = np.unique(frame["feed_id"].to_numpy(), return_index=True, return_counts=True)
    if np.any(frame["feed_size"].to_numpy()[starts] != groups):
        raise ValueError("Only complete feeds may enter the loss")
    target = frame["target"].to_numpy().astype(float)
    count = np.add.reduceat(target, starts).astype(int)
    if np.any(count < 1):
        raise ValueError("Undefined training normalization")
    idcg = np.r_[0., np.cumsum(1/np.log2(2+np.arange(count.max())))][count]
    mass = count / idcg
    total = mass.sum()
    y = target / np.repeat(idcg, groups)
    def objective(coef):
        scores = offset + x @ coef
        peaks = np.maximum.reduceat(scores, starts)
        exp_scores = np.exp(scores - np.repeat(peaks, groups))
        sums = np.add.reduceat(exp_scores, starts)
        ce = (mass @ (peaks + np.log(sums)) - y @ scores) / total
        grad_rows = (exp_scores * np.repeat(mass / sums, groups) - y) / total
        return ce + .5*ridge*(coef @ coef), x.T @ grad_rows + ridge*coef
    result = minimize(objective, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True, bounds=bounds,
                      options={"ftol":1e-12, "gtol":1e-8, "maxiter":200})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def predict(train, test):
    base = baseline_features(train)
    anchor = fit_loss(base, np.zeros(len(base)), train, .0001, [(1e-6,None)]*base.shape[1])
    train_score = base @ anchor
    test_score = baseline_features(test) @ anchor
    estimates = {}
    report = {"anchor":anchor.tolist(), "arms":{}}
    for arm, prefix in ARMS.items():
        x, observed, names = signal_features(train, prefix)
        z, covered, _ = signal_features(test, prefix)
        center = x[observed].mean(axis=0)
        scale = x[observed].std(axis=0).clip(min=.1)
        x = ((x-center)/scale).clip(-6.,6.) * observed[:,None]
        z = ((z-center)/scale).clip(-6.,6.) * covered[:,None]
        coef = fit_loss(x, train_score, train, RIDGE)
        estimates[arm] = test_score + z @ coef
        report["arms"][arm] = {k:float(v) for k,v in zip(names,coef,strict=True)}
    return estimates, report


def main():
    train, held = join_rows()
    oof = {arm:np.full(len(train), np.nan) for arm in ARMS}
    fold = train["fold"].to_numpy()
    for k in (0,1,2):
        pred, _ = predict(train.filter(fold != k), train.filter(fold == k))
        for arm in ARMS:
            oof[arm][fold == k] = pred[arm]
    if not all(np.isfinite(v).all() for v in oof.values()):
        raise ValueError("Incomplete training replay")
    feed, item, target = (train[col].to_numpy() for col in (*KEYS,"target"))
    base = per_feed_ndcg(feed, target, -train["rank"].to_numpy().astype(float))[1]
    cv = {}
    for arm, scores in oof.items():
        ndcg = per_feed_ndcg(feed,target,ordinal(feed,item,scores))[1]
        cv[arm] = {"ndcg":float(ndcg.mean()), "delta_vs_r02":float((ndcg-base).mean())}
    estimates, report = predict(train, held)
    out = held.select(*KEYS,pl.col("rank").alias("r02_rank"),"available").with_columns(
        *[pl.Series(arm, score) for arm, score in estimates.items()])
    path = WORK / "predictions.parquet"
    stage = path.with_suffix(".partial")
    out.write_parquet(stage,compression="zstd")
    stage.replace(path)
    report.update({"fit_feeds":train["feed_id"].n_unique(),"fit_rows":len(train),"oof":cv,
                   "fit_ndcg_r02":float(base.mean()), "candidates_sha256":digest(CANDIDATES),
                   "features_sha256":digest(WORK/"features.parquet"), "predictions_sha256":digest(path)})
    (HERE/"training.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(cv), flush=True)


if __name__ == "__main__":
    main()
