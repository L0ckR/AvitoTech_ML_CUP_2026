"""Learn the signed utility of one literal top-ten swap from randomized co-impressions."""

import gc
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.learner.fit import OOF

WORK = Path("/tmp/avito-old-interest-duel")
SEED = 20261120
GEOMETRY = ["duel_item_cos", "duel_old_overlap", "duel_old_anchor_gap", "duel_old_mean_gap",
            "duel_recent_victim_gap", "duel_recent_available"]
CHRON = ["episodes85", "episodes80", "span85", "last85", "gap85", "latest_bout85"]
ARMS = ["signal", "orderfree", "control"]
PARAMS = dict(objective="regression", num_leaves=15, learning_rate=.045, min_data_in_leaf=1200,
              max_bin=63, lambda_l2=120., verbosity=-1, seed=SEED, deterministic=True,
              force_col_wise=True, num_threads=8, max_cat_threshold=16, cat_smooth=20.)
ROUNDS = 80


def pair_table(frame, geometry, training):
    frame = frame.sort("feed_id", "item_id")
    feed = frame["feed_id"].to_numpy()
    item = frame["item_id"].to_numpy()
    pos = frame["rank"].to_numpy()
    old = frame["raw_old_only"].to_numpy().astype(bool)
    ids, starts, sizes = np.unique(feed, return_index=True, return_counts=True)
    challengers, incumbents = [], []
    counts = np.zeros(len(ids), np.int64)
    eligible_c = old & (pos > 10)
    for g, (start, size) in enumerate(zip(starts, sizes, strict=True)):
        rows = slice(start, start + size)
        c = start + np.flatnonzero(eligible_c[rows])
        i = start + np.flatnonzero(pos[rows] <= 10)
        if c.size:
            if len(i) != 10:
                raise ValueError("Eligible feed is missing incumbents")
            challengers.append(np.repeat(c, len(i)))
            incumbents.append(np.tile(i, len(c)))
            counts[g] = len(i) * len(c)
    c, i = np.concatenate(challengers), np.concatenate(incumbents)
    group = np.repeat(np.arange(len(ids)), counts)
    eligible = np.flatnonzero(counts)
    offsets = np.r_[0, np.cumsum(counts[eligible])[:-1]]
    geo = geometry.filter(pl.col("feed_id").is_in(pl.Series(ids).cast(geometry.schema["feed_id"]).implode()))
    for key, values in [("feed_id", feed[c]), ("challenger_id", item[c]), ("incumbent_id", item[i])]:
        np.testing.assert_array_equal(geo[key].to_numpy(), values)

    feature_list = []
    names = []
    def add(name, values):
        names.append(name)
        feature_list.append(np.asarray(values, dtype=np.float32))

    dcg = np.r_[0., 1 / np.log2(np.arange(1, int(pos.max()) + 1) + 1.)]
    gap = dcg[pos[i]] - dcg[pos[c]]
    add("log_feed_size", np.log1p(sizes[group]))
    add("challenger_rank", np.log(pos[c]))
    add("incumbent_rank", pos[i])
    add("discount_difference", gap)
    add("challenger_rank_percentile", pos[c] / sizes[group])
    for model in ["nn_666", "nn_42", "nn_2026", "catboost", "lightgbm", "production"]:
        v = frame[model + "_robust"].to_numpy()
        add(model + "_difference", v[c] - v[i])
        add(model + "_challenger", v[c])
        p = frame[model + "_rank"].to_numpy()
        add(model + "_rank_difference", p[c] - p[i])
    for key in ["f1", "f2", "f3", "f4", "f5", "f1_feed_rank", "f2_feed_rank", "f3_feed_rank",
                "f4_feed_rank", "f5_feed_rank", "embedding_cosine", "old_max", "recent_max",
                "old_n85", "old_n80", "recent_n85", "history_category_id_count", "slate_same_category_max",
                "feed_category_count", "item_log_views", "item_engagement", "item_log_history_users"]:
        v = frame[key].to_numpy().astype(np.float32)
        if key in ("old_n85", "old_n80", "recent_n85", "history_category_id_count", "feed_category_count"):
            v = np.log1p(v)
        add(key + "_difference", v[c] - v[i])
        if key in ("f1", "f4", "f5", "old_n85", "old_max", "recent_max", "embedding_cosine", "item_engagement"):
            add(key + "_challenger", v[c])
    add("incumbent_has_old_interest", old[i])
    cat = frame["category_id"].to_numpy()
    add("challenger_category", cat[c])
    add("incumbent_category", cat[i])
    add("same_category", cat[c] == cat[i])
    add("history_length", np.log1p(frame["history_length"].to_numpy()[c]))
    for key in GEOMETRY:
        add(key, geo[key].to_numpy())
    base_width = len(names)
    for key in CHRON:
        v = frame["true_" + key].to_numpy().astype(np.float32)
        add(key + "_challenger", v[c])
        add(key + "_difference", v[c] - v[i])
    x = np.column_stack(feature_list)
    if np.isinf(x).any():
        raise ValueError("Infinite pair input")
    user = frame["user_id"].to_numpy()[starts]
    data = dict(x=x, names=names, base_width=base_width, group=group, count=counts, eligible=eligible,
                offsets=offsets, gap=gap, feed=ids, c_id=item[c], i_id=item[i], user=user,
                wave=frame["wave"].to_numpy()[starts])
    y = frame["target"].to_numpy().astype(int)
    if training:
        if not np.isin(y, [0, 1]).all():
            raise ValueError("Training requires observed binary choices")
        positive = np.add.reduceat(y, starts)
        idcg = np.r_[0., np.cumsum(dcg[1:])][positive]
        if min(idcg) <= 0:
            raise ValueError("Missing observed positive in randomized feed")
        shuffled = y.copy()
        rng = np.random.default_rng(SEED)
        for start, size in zip(starts, sizes, strict=True):
            rows = start + np.arange(size)
            pool = rows[eligible_c[rows] | (pos[rows] <= 10)]
            # Buckets do not cross roles: old challengers are always at rank 11 or later.
            bucket = np.searchsorted([3, 6, 10, 20, 50, 100], pos[pool])
            for k in np.unique(bucket):
                select = pool[bucket == k]
                shuffled[select] = y[rng.permutation(select)]
        raw = y[c] - y[i]
        shadow = shuffled[c] - shuffled[i]
        np.testing.assert_array_equal(np.add.reduceat(raw, offsets), np.add.reduceat(shadow, offsets))
        data.update(target=raw / idcg[group], permuted=shadow / idcg[group],
                    weight=1. / counts[group], roles={
                        "challenger_only": int((raw == 1).sum()), "incumbent_only": int((raw == -1).sum()),
                        "both_positive": int(((y[c] == 1) & (y[i] == 1)).sum()),
                        "both_zero": int(((y[c] == 0) & (y[i] == 0)).sum()),
                        "pairs_relabelled_by_placebo": int((raw != shadow).sum()),
                        "eligible_feeds": len(eligible), "feeds_with_discordance": int(np.unique(group[raw != 0]).size),
                    })
    elif not (y == -1).all():
        raise ValueError("Expected blinded held outcomes")
    return data


def best(data, gain):
    if not np.isfinite(gain).all():
        raise ValueError("Missing expected gain")
    maximum = np.maximum.reduceat(gain, data["offsets"])
    matches = np.flatnonzero(gain == np.repeat(maximum, data["count"][data["eligible"]]))
    # Enumeration is lexicographic by challenger and incumbent IDs within each feed.
    first = matches[np.r_[True, np.diff(data["group"][matches]) != 0]]
    peak = np.full(len(data["feed"]), -np.inf)
    chosen = np.full(len(peak), -1, dtype=int)
    chosen[data["eligible"]] = first
    peak[data["eligible"]] = maximum
    return peak, chosen


def fit_arm(train, held, folds, arm):
    width = train["base_width"] if arm == "orderfree" else len(train["names"])
    names = train["names"][:width]
    cat = [names.index(k) for k in ("challenger_category", "incumbent_category")]
    x = np.ascontiguousarray(train["x"][:, :width])
    y = train["permuted"] if arm == "control" else train["target"]
    row_fold = folds[train["group"]]
    oof_gain = np.full(len(y), np.nan)
    for k in [0, 1, 2, -1]:
        out_of_fold = k >= 0
        keep = row_fold != k
        w = train["weight"][keep]
        train_set = lgb.Dataset(x[keep] if out_of_fold else x, label=y[keep], weight=w / w.mean(),
                                feature_name=names, categorical_feature=cat)
        model = lgb.train(PARAMS, train_set, num_boost_round=ROUNDS)
        if out_of_fold:
            oof_gain[~keep] = model.predict(x[~keep], num_threads=8) * train["gap"][~keep]
        else:
            raw = model.predict(held["x"][:, :width], num_threads=8)
            held_gain = raw * held["gap"]
        print(arm, "finished fold", k, flush=True)
        del model, train_set
        gc.collect()
    peak_fit, best_fit = best(train, oof_gain)
    e = train["eligible"]
    threshold = max(0., float(np.quantile(peak_fit[e], .9)))
    accepted = e[peak_fit[e] > threshold]
    observed_gain = train["target"] * train["gap"]
    executed_gain = observed_gain[best_fit[accepted]]
    peak, which = best(held, held_gain)
    choose = which >= 0
    prefix = "" if arm == "signal" else arm + "_"
    out = {prefix + "accept": peak > threshold, prefix + "expected_gain": np.where(choose, peak, np.nan)}
    for stem, field in [("challenger_id", "c_id"), ("incumbent_id", "i_id")]:
        ids = np.full(len(choose), -1, np.int64)
        ids[choose] = held[field][which[choose]]
        out[prefix + stem] = ids
    report = {
        "features": names, "positive_and_oof_quantile_threshold": threshold,
        "eligible_oof": len(e), "accepted_oof": len(accepted),
        "helped_oof": int((executed_gain > 0).sum()), "hurt_oof": int((executed_gain < 0).sum()),
        "oof_delta_over_all_fit_feeds": float(executed_gain.sum() / len(train["feed"])),
    }
    return out, report


def main():
    candidate_path, geometry_path = (WORK / f"{name}.parquet" for name in ("candidates", "geometry"))
    frame = pl.read_parquet(candidate_path)
    geometry = pl.read_parquet(geometry_path).sort("feed_id", "challenger_id", "incumbent_id")
    fit = pair_table(frame.filter(pl.col("wave") == 0), geometry, True)
    held = pair_table(frame.filter(pl.col("wave") > 0), geometry, False)
    if (len(fit["feed"]), len(held["feed"]), len(fit["group"]), len(held["group"])) != (7533, 6880, 1094000, 992130):
        raise ValueError("Incomplete pair population")
    del frame, geometry
    assignments = pl.read_parquet(OOF / "folds.parquet").sort("feed_id")
    sampled = assignments.filter(pl.col("feed_id").is_in(pl.Series(fit["feed"]).cast(pl.Int32).implode()))
    np.testing.assert_array_equal(sampled["feed_id"].to_numpy(), fit["feed"])
    if sampled.group_by("user_group").agg(pl.col("fold").n_unique())["fold"].max() != 1:
        raise ValueError("Known user occurs in multiple folds")
    folds = sampled["fold"].to_numpy()
    report = {"parameters": PARAMS, "rounds": ROUNDS, "fit": fit["roles"], "arms": {},
              "fit_pairs": len(fit["group"]), "held_pairs": len(held["group"]),
              "fit_feeds": len(fit["feed"]), "held_feeds": len(held["feed"]),
              "inputs_sha256": digest(candidate_path), "geometry_sha256": digest(geometry_path)}
    decisions = {"feed_id": held["feed"].astype(np.int64)}
    for arm in ARMS:
        columns, info = fit_arm(fit, held, folds, arm)
        decisions.update(columns)
        report["arms"][arm] = info
    path = WORK / "decisions.parquet"
    partial = path.with_suffix(".partial")
    pl.DataFrame(decisions).write_parquet(partial, compression="zstd")
    partial.replace(path)
    report["decisions_sha256"] = digest(path)
    (HERE / "training.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Frozen policies saved", flush=True)


if __name__ == "__main__":
    main()
