"""Predict the gain and total displacement cost of a single fixed rank-ten insertion."""

import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.old_interest_tenth.insertion_gate.inputs import CANDIDATES, CHOICES, OOF, WORK

RIDGE = .001
CAL_RIDGE = .005
MIX = (0., .5, 1.)
BASE_KEYS = ["feed_id", "item_id"]
TREE = dict(objective="cross_entropy", num_leaves=15, learning_rate=.05, min_data_in_leaf=600,
            lambda_l2=15., max_bin=63, deterministic=True, force_col_wise=True, num_threads=6,
            seed=20261120, verbosity=-1)


def tables():
    rows = pl.read_parquet(WORK / "rows.parquet").sort("feed_id", "rank")
    observed = rows.filter(pl.col("wave") == 0)
    held = rows.filter(pl.col("wave") > 0)
    fit = pl.scan_parquet(CANDIDATES).filter(pl.col("wave") == 0).collect()
    folds = pl.read_parquet(OOF / "folds.parquet").with_columns(pl.col("feed_id").cast(pl.Int64))
    if folds.group_by("user_group").agg(pl.col("fold").n_unique())["fold"].max() != 1:
        raise ValueError("User overlap across OOF folds")
    context = observed.filter(pl.col("is_challenger")).select("feed_id", "challenger_id", "challenger_count", "challenger_rank")
    fit = (fit.join(context, on="feed_id", how="left", validate="m:1")
           .join(folds.select("feed_id", "fold"), on="feed_id", how="left", validate="m:1")
           .join(observed.select(*BASE_KEYS, "discount_delta"), on=BASE_KEYS, how="left", validate="1:1")
           .with_columns(pl.col("challenger_count", "challenger_rank", "discount_delta").fill_null(0),
                         (pl.col("item_id") == pl.col("challenger_id")).fill_null(False).alias("is_challenger"))
           .sort("feed_id", "rank"))
    if fit["fold"].null_count() or fit.height != 726714 or fit["feed_id"].n_unique() != 7533:
        raise ValueError("Incomplete early randomized roster")
    _, starts, sizes = np.unique(fit["feed_id"], return_index=True, return_counts=True)
    y = fit["target"].to_numpy()
    if not np.isin(y, [0,1]).all() or not ((held["target"] == -1) & (held["target_mass"] == -1.)).all():
        raise ValueError("Wrong separation of training and held outcomes")
    pos = np.add.reduceat(y.astype(np.int64), starts)
    if np.min(pos) < 1:
        raise ValueError("Invalid IDCG in fit")
    ideal = np.r_[0., np.cumsum(1 / np.log2(np.arange(pos.max()) + 2.))][pos]
    target = y / np.repeat(ideal, sizes)
    affected = fit["discount_delta"].to_numpy() != 0
    if not fit.filter(affected).select(BASE_KEYS).equals(observed.select(BASE_KEYS)):
        raise ValueError("Affected subsets do not match")
    np.testing.assert_allclose(target[affected], observed["target_mass"], rtol=0, atol=1e-12)
    return fit, observed, held, target, affected


def design(frame):
    def arr(k):
        return frame[k].to_numpy().astype(np.float64)

    rank, size, role = arr("rank"), arr("feed_size"), arr("is_challenger")
    r02 = logit(1 - (rank - .5) / size)
    prod = arr("production_robust")
    nn = np.stack([arr("nn_" + str(seed) + "_robust") for seed in (666, 42, 2026)], axis=1)
    columns = {"log_size": np.log(size), "log_rank": np.log(rank), "r02": r02,
               "nn_average": nn.mean(axis=1), "nn_spread": nn.std(axis=1), "production_score": prod,
               "production_logit_rank": logit(np.clip(arr("production_rank")-.5/size, 1e-6, 1-1e-6)),
               "catboost_score": arr("catboost_robust"), "lightgbm_score": arr("lightgbm_robust"),
               "challenger": role, "challenger_production": role * prod, "challenger_r02": role * r02,
               "log_pool_size": np.log1p(arr("challenger_count")), "old_only": arr("raw_old_only"),
               "log_prior_bouts": np.log1p(arr("true_episodes85")),
               "log_history_length": np.log1p(arr("history_length")),
               "log_old_match_count": np.log1p(arr("old_n85")),
               "log_category_frequency": np.log1p(arr("history_category_id_count")),
               "category_share": arr("feed_category_count")/size}
    for k in ["old_max", "recent_max", "embedding_cosine", "item_log_views", "item_engagement",
              *(f"f{i}_feed_rank" for i in range(1, 6))]:
        columns[k] = arr(k)
    x = np.column_stack(list(columns.values()))
    if not np.isfinite(x).all():
        raise ValueError("Missing model input")
    return x


def weights(delta):
    gain, cost = np.maximum(delta, 0.), np.maximum(-delta, 0.)
    return .8 / len(delta) + .1 * gain / gain.sum() + .1 * cost / cost.sum()


def mass_predictions(x, y, delta, request, arms=(0, 1)):
    w = weights(delta)
    scores = np.zeros((len(request), 2))
    if 0 in arms:
        center = np.average(x, axis=0, weights=w)
        scale = np.sqrt(np.average((x - center)**2, axis=0, weights=w)).clip(.05)
        fit_x = ((x-center)/scale).clip(-6,6)
        start = np.r_[logit(np.dot(w,y)), np.zeros(x.shape[1])]

        def loss(coef):
            v = fit_x @ coef[1:] + coef[0]
            error = w * (expit(v) - y)
            value = w @ (np.logaddexp(0., v) - y*v) + .5 * RIDGE * np.dot(coef[1:], coef[1:])
            return value, np.r_[error.sum(), fit_x.T @ error + RIDGE*coef[1:]]

        fitted = minimize(loss, start, jac=True, method="L-BFGS-B", options={"maxiter": 200, "ftol": 1e-12})
        if not fitted.success:
            raise RuntimeError(fitted.message)
        scores[:,0] = expit(((request-center)/scale).clip(-6,6) @ fitted.x[1:] + fitted.x[0])
    if 1 in arms:
        data = lgb.Dataset(x, label=y, weight=w*len(w))
        tree = lgb.train(TREE, data, num_boost_round=100)
        scores[:,1] = tree.predict(request, num_threads=TREE["num_threads"])
    return scores


def parts(rows, mass):
    feeds, starts, sizes = np.unique(rows["feed_id"], return_index=True, return_counts=True)
    dd = rows["discount_delta"].to_numpy()
    up = np.maximum(0., dd)
    down = np.maximum(0., -dd)
    budget = np.add.reduceat(up, starts)
    np.testing.assert_allclose(budget, np.add.reduceat(down, starts), atol=1e-12, rtol=0)
    if budget.min() <= 0 or np.any(np.add.reduceat((up>0).astype(int), starts) != 1):
        raise ValueError("Expected one legal insertion per feed")
    # Normalizing both roles by the same discount interval gives two mass values in [0,1].
    normalized = np.column_stack([np.add.reduceat(mass * v, starts) / budget for v in (up, down)])
    return feeds, starts, budget, normalized.clip(0., 1.)


def calibrate(prob, observed, exposure):
    logits = logit(np.clip(prob, 1e-7, 1-1e-7))
    w = exposure / exposure.sum()
    def loss(coef):
        v = coef[0] + coef[1] * logits
        slope_delta = coef[1] - 1
        residual = w * (expit(v) - observed)
        value = w @ (np.logaddexp(0., v) - observed * v) + .5 * CAL_RIDGE * slope_delta**2
        return value, np.array([residual.sum(), residual @ logits + CAL_RIDGE*slope_delta])
    opt = minimize(loss, [0.,1.], jac=True, method="L-BFGS-B", bounds=[(None,None),(.25,2.)],
                   options={"ftol":1e-14, "gtol":1e-9})
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x


def apply_calibration(x, params):
    return expit(params[:,0] + params[:,1] * logit(np.clip(x,1e-7,1-1e-7)))


def select_model(oof, rows):
    _, starts, exposure, observed = parts(rows, rows["target_mass"].to_numpy())
    fold = rows["fold"].to_numpy()[starts]
    report, models = {}, {}
    eps = 1e-9
    for weight in MIX:
        mix = oof @ np.array([1.-weight,weight])
        raw = parts(rows, mix)[3]
        predicted = np.full_like(raw, np.nan)
        for k in (0,1,2):
            fit = fold != k
            params = np.stack([calibrate(raw[fit,j], observed[fit,j], exposure[fit]) for j in (0,1)])
            predicted[~fit] = apply_calibration(raw[~fit], params)
        pred = np.clip(predicted, eps, 1-eps)
        ce = -(observed*np.log(pred)+(1-observed)*np.log1p(-pred))
        loss = np.average(ce, axis=0, weights=exposure)
        allowed = pred[:,0] > pred[:,1]
        actual = (observed[:,0] - observed[:,1]) * exposure
        report[weight] = {"gain_loss":float(loss[0]),"cost_loss":float(loss[1]),
                          "mean_loss_for_selection":float(loss.mean()), "oof_accept":int(allowed.sum()),
                          "observed_oof_delta_over_7533":float(actual[allowed].sum()/7533)}
        models[weight] = np.stack([calibrate(raw[:,j],observed[:,j],exposure) for j in (0,1)])
    selected = min(MIX, key=lambda w: (report[w]["mean_loss_for_selection"],w))
    return selected, models[selected], report


def main():
    fit, observed, held, y, affected = tables()
    x = design(fit)
    f = fit["fold"].to_numpy()
    oof = np.full((int(affected.sum()),2),np.nan)
    dd = fit["discount_delta"].to_numpy()
    for k in (0,1,2):
        keep = f != k
        oof[f[affected] == k] = mass_predictions(x[keep], y[keep], dd[keep], x[~keep & affected])
        print("Completed initial fold",k,flush=True)
    if not np.isfinite(oof).all():
        raise ValueError("Missing out-of-fold mass prediction")
    weight, model_cal, cv = select_model(oof, observed)
    mixture = np.array([1-weight,weight])
    held_mass = mass_predictions(x,y,dd,design(held),np.flatnonzero(mixture)) @ mixture
    feeds, starts, exposure, raw = parts(held, held_mass)
    gain, cost = (exposure[:,None] * apply_calibration(raw, model_cal)).T
    decisions = pl.DataFrame({"feed_id":feeds,"production_id":held["challenger_id"].to_numpy()[starts],
                              "gain_pred":gain,"cost_pred":cost,"accept":gain > cost})
    roster = pl.read_parquet(CHOICES, columns=["feed_id","production_id"]).sort("feed_id")
    out = (roster.join(decisions, on=["feed_id","production_id"], how="left", validate="1:1", maintain_order="left")
           .with_columns(pl.col("gain_pred","cost_pred").fill_null(0.),pl.col("accept").fill_null(False)))
    if len(out)!=6880 or not np.array_equal(out["gain_pred"].to_numpy()>0.,out["production_id"].to_numpy()>=0):
        raise ValueError("Decision roster differs from frozen policy")
    dest = WORK / "decisions.parquet"
    tmp = dest.with_suffix(".partial")
    out.write_parquet(tmp, compression="zstd")
    tmp.replace(dest)
    report = {"fit_feeds":fit["feed_id"].n_unique(),"fit_rows":len(fit),"fit_affected_rows":len(observed),
              "fit_eligible_feeds":observed["feed_id"].n_unique(),"oof_comparison":cv,
              "selected_tree_weight":weight,"role_calibrations_intercept_slope":model_cal.tolist(),
              "rows_sha256":digest(WORK/"rows.parquet"),"decisions_sha256":digest(dest)}
    (HERE/"training.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("Final predictions saved", report, flush=True)


if __name__ == "__main__":
    main()
