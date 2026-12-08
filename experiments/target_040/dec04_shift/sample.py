"""Cross-fit a test-vs-train density ratio on label-free, order-invariant feed summaries."""
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from ..dec04_exposure import fit, matrix
from ..fdx_pilot.train import training_indices

OUT = fit.OUT.parent / "dec04_shift"
DETECTOR = fit.OUT.parent / "dec04_native/panel-context-gaps.npz"
ARMS = ("uniform", "recent", "random", "density", "joint")
BUDGET = 24576
RANDOM_SEED = 120487
FEATURES = ["log_size", "log_history", "anonymous", "candidate_missing", "history_missing"]
for field in range(1, 6):
    FEATURES.extend(f"f{field}_{suffix}" for suffix in ("avg", "std", "low", "high"))
for prefix in ("candidate", "history"):
    FEATURES.extend(f"{prefix}_category_bin_{i}" for i in range(16))
FEATURES += ["category_similarity", "candidate_category_concentration", "history_category_concentration"]
FEATURES += [f"history_event_{j}" for j in (1, 2, 3, 4, 5)]
FEATURES += [f"history_source_{j}" for j in (0, 1, 2, 3, 4, 5, 6, 7)]


def fp(data):
    return hashlib.sha256(np.asarray(data, "<i8")).hexdigest()


def flat_rows(offsets, sizes):
    index = np.repeat(np.arange(len(sizes)), sizes)
    rows = np.arange(len(index)) + (offsets - (np.cumsum(sizes) - sizes))[index]
    return index, rows


def fractions(values, groups, sizes, bins):
    cells = np.bincount(groups * bins + values, minlength=len(sizes)*bins).reshape(-1, bins)
    return cells / np.maximum(sizes[:, None], 1)


def summarize(table, ids, split):
    folder = fit.FLAT/split
    load = lambda name: np.load(folder/(name+".npy"), mmap_mode="r")
    numeric = [load(f"cand_f{j}") for j in range(1, 6)]
    cc, hc, et, source, ce, he = map(load, ("cand_category_id", "hist_category_id", "hist_event_type",
                                             "hist_event_source", "cand_emb_idx", "hist_emb_idx"))
    n, nh, co, ho, users = [table[k].to_numpy()[ids] for k in ("M", "H", "cand_off", "hist_off", "user_id")]
    result = np.empty((len(ids), len(FEATURES)), "f")
    for start in range(0, len(ids), 1024):
        sel = slice(start, start+1024)
        sz, hs = n[sel], nh[sel]
        g, cr = flat_rows(co[sel], sz)
        gh, hr = flat_rows(ho[sel], hs)
        def avg(v):
            return np.bincount(g, v, minlength=len(sz)) / sz
        def hist(v):
            return np.bincount(gh, v, minlength=len(sz)) / np.maximum(hs, 1)
        cols = [np.log1p(sz), np.log1p(hs), users[sel] <= 0, avg(ce[cr] < 0), hist(he[hr] < 0)]
        for col in numeric:
            v = np.nan_to_num(col[cr].astype("f"), nan=0.5)
            mu = avg(v)
            cols.extend([mu, np.sqrt(np.maximum(avg(v*v)-mu*mu, 0)), avg(v < .15), avg(v > .85)])
        ca = fractions(cc[cr].astype("i8") % 16, g, sz, 16)
        ha = fractions(hc[hr].astype("i8") % 16, gh, hs, 16)
        cols.extend(ca.T)
        cols.extend(ha.T)
        cols.extend([(ca*ha).sum(1), (ca*ca).sum(1), (ha*ha).sum(1)])
        events, channels = et[hr], source[hr]
        for j in (1, 2, 3, 4):
            cols.append(hist(events == j))
        cols.append(hist(events >= 5))
        for j in range(7):
            cols.append(hist(channels == j))
        cols.append(hist(channels >= 7))
        result[sel] = np.column_stack(cols)
    if not np.isfinite(result).all():
        raise ValueError(f"Nonfinite {split} domain inputs")
    return result


def density(inputs, users, target):
    # Anonymous feed IDs are replaced with independent random folds; identified users always stay together.
    rng = np.random.default_rng(RANDOM_SEED)
    folds = np.remainder(users.astype("i8")*2654435761 + 717, 3)
    folds[users <= 0] = rng.integers(3, size=(users <= 0).sum())
    prob = np.empty(len(users), "f")
    gains = []
    for k in range(3):
        train = folds != k
        ds = lgb.Dataset(inputs[train], label=target[train], feature_name=FEATURES)
        model = lgb.train(dict(objective="binary", num_leaves=19, min_data_in_leaf=110,
                          learning_rate=.055, max_bin=95, num_threads=3, force_col_wise=True, verbosity=-1,
                          lambda_l2=10, seed=RANDOM_SEED, deterministic=True), ds, num_boost_round=160)
        prob[~train] = model.predict(inputs[~train], num_threads=3)
        gains.append(model.feature_importance(importance_type="gain"))
    odds = prob.clip(.0001, .9999) / (1 - prob.clip(.0001, .9999))
    ratio = odds*(~target).sum()/target.sum()
    return ratio, dict(oof_auc=float(roc_auc_score(target, prob)), folds=3, target_feeds=int(target.sum()),
                      domain_features=FEATURES, gain=dict(zip(FEATURES, np.mean(gains, axis=0).tolist())))


def balance(context, ids, test, selected):
    uniform = context[np.searchsorted(ids, selected["uniform"])]
    scale = np.sqrt((uniform.var(axis=0)+test.var(axis=0))*.5).clip(1e-4)
    target_means = test.mean(axis=0)
    report = {}
    for arm, cohort in selected.items():
        subset = context[np.searchsorted(ids,cohort)]
        delta = (subset.mean(axis=0)-target_means)/scale
        top = np.argsort(np.abs(delta))[-5:][::-1]
        report[arm] = dict(mean_abs_standardized_gap=float(np.abs(delta).mean()),
                           largest={FEATURES[i]:float(delta[i]) for i in top})
    return report


def prepare():
    OUT.mkdir(exist_ok=True, parents=True)
    table = pl.read_parquet(fit.FLAT/"train/feeds.parquet")
    target = pl.read_parquet(fit.FLAT/"test/feeds.parquet")
    validation_users = pl.read_parquet(fit.FLAT/"val/feeds.parquet", columns=["user_id"])["user_id"].to_numpy()
    forbidden = np.unique(np.r_[validation_users, target["user_id"].to_numpy()])
    detector = np.load(DETECTOR)
    source = detector["roster"]
    assert np.array_equal(source, training_indices(len(table), 630242, 20261202)[:630241])
    users = table["user_id"].to_numpy()[source]
    keep = ~np.isin(users, forbidden[forbidden > 0])
    ids, users, prandom = source[keep], users[keep], detector["prob"][keep]
    timestamp = table["timestamp"].to_numpy()[ids]
    age_days = (timestamp.max()-timestamp)/86400
    context = summarize(table, ids, "train")
    test_context = summarize(target, np.arange(len(target)), "test")
    features = np.concatenate((context, test_context))
    is_test = np.arange(len(features)) >= len(ids)
    ratio, audit = density(features, np.r_[users, target["user_id"].to_numpy()], is_test)
    ratio = ratio[:len(ids)]
    np.savez(OUT/"density.npz", ids=ids, ratio=ratio, prandom=prandom, age_days=age_days)
    capped = np.clip(ratio, .05, 20)
    weights = dict(uniform=np.ones(len(ids)), recent=2.**(-age_days/3),
                   random=.06+prandom.astype("d")**2, density=capped,
                   joint=(.06+prandom.astype("d")**2)*np.sqrt(capped)*2.**(-age_days/5))
    # A shared exponential draw couples all arms without replacement.
    priority = np.random.default_rng(RANDOM_SEED).exponential(size=len(ids))
    selected, details = {}, {}
    for name in ARMS:
        rank = priority / weights[name]
        ix = np.sort(np.argpartition(rank, BUDGET-1)[:BUDGET])
        selected[name] = ids[ix]
        details[name] = dict(avg_p_random=float(prandom[ix].mean()), avg_density=float(ratio[ix].mean()),
                             avg_age_days=float(age_days[ix].mean()), mean_size=float(np.expm1(context[ix,0]).mean()),
                             overlap_with_uniform=int(np.isin(ids[ix], selected["uniform"]).sum()), sha256=fp(ids[ix]))
    union = np.unique(np.concatenate(list(selected.values())))
    u = np.searchsorted(ids, union)
    both = np.arange(len(union))
    np.savez(OUT/"arms.npz", **selected)
    np.savez(OUT/"build.npz", roster=union, uniform=both, adapted=both, prob=prandom[u])
    audit.update(raw_train=len(table), bounded_roster=len(source), eligible_source=len(ids), source_roster_sha256=fp(source),
                 union=len(union), arm_size=BUDGET, arms=details, test_source_ratio_quantile=np.quantile(ratio,[0,.1,.5,.9,.99,1]).tolist(),
                 source_input_clicks_used=0, validation_input_clicks_used=0, target_balance=balance(context,ids,test_context,selected))
    (OUT/"sample.json").write_text(json.dumps(audit, indent=2)+"\n")
    print("sample",audit["oof_auc"], "union",len(union),details,flush=True)
    matrix.build("train",len(union),OUT/"build.npz",OUT)


if __name__ == "__main__":
    prepare()
