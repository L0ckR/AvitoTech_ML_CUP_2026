"""Predict category mass from strict history and test transfer to random feeds."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.special import log_softmax

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from experiments.target_039.category_mass import measure as old
from experiments.neural_fulltrain_20261117.compare import paired_bootstrap

SEED = 20261119
N_CATEGORIES = 53
PREFIX, CONTEXT = 16, 128
ROUNDS = 96
TRAIN_END = int(datetime(2026, 9, 15, tzinfo=timezone.utc).timestamp())
HELD_START = int(datetime(2026, 9, 17, tzinfo=timezone.utc).timestamp())
HISTORY = ("history__item_id", "history__category_id", "history__event_type", "history__event_source")
CATEGORY = np.arange(1, N_CATEGORIES + 1)
MANIFEST = Path("/tmp/avito-hindsight-expanded-039/inventory.json")
SID = ROOT / "solution/sid-next-item-20261118/per_feed.parquet"
ARMS = ("high", "all", "placebo")


def context_features(category, event, source):
    valid = (category >= 1) & (category <= N_CATEGORIES)
    cat, et, src = category[valid], event[valid], source[valid]
    age = np.flatnonzero(valid)
    recency = np.exp2(-age / 24)

    def counts(mask, weights=None):
        return np.bincount(cat[mask], weights=None if weights is None else weights[mask],
                           minlength=N_CATEGORIES + 1)[1:]

    channels = [CATEGORY, np.full(N_CATEGORIES, np.log1p(len(category))),
                np.full(N_CATEGORIES, np.log1p(np.unique(cat).size))]
    for begin, end in ((0, 8), (8, 32), (32, 64), (64, CONTEXT)):
        mask = (age >= begin) & (age < end)
        channels.extend((np.log1p(counts(mask)), np.log1p(counts(mask & (et > 1)))))
    for kind in range(11):
        channels.append(np.log1p(counts(et == kind, recency)))
    for origin in (src == 0, src == 1, src > 1):
        channels.append(np.log1p(counts(origin, recency)))
        channels.append(np.log1p(counts(origin & (et > 1), recency)))
    last = np.full(N_CATEGORIES, CONTEXT)
    np.minimum.at(last, cat - 1, age)
    channels.append(np.log1p(last))
    return np.column_stack(channels).astype(np.float32)


def read_production(manifest):
    paths = [row["path"] for _, row in sorted(json.loads(manifest.read_text()).items())]
    if len(set(paths)) != 62:
        raise ValueError("Expected the 62 distinct verified production shards")
    randomized = pl.scan_parquet(sorted(old.DATA.glob("*.parquet"))).select("user_id")
    users = randomized.filter(pl.col("user_id") > 0).unique().collect()
    cohort = pl.col("user_id").hash(seed=SEED) % 7 == 0
    allowed = (cohort & (pl.col("timestamp") >= HELD_START)) | (~cohort & (pl.col("timestamp") < TRAIN_END))
    sample = (
        pl.scan_parquet(paths)
        .filter((pl.col("feed_id") % 11 == 0) & (pl.col("user_id") > 0) & allowed
                & (pl.col(HISTORY[0]).list.len() >= PREFIX + 8))
        .select("feed_id", "timestamp", "user_id", HISTORY[0],
                *[pl.col(k).list.head(PREFIX + CONTEXT) for k in HISTORY[1:]])
        .join(users.lazy(), on="user_id", how="anti")
        .sort("timestamp", "feed_id").collect()
    )
    first = set()
    x, y_high, y_all, meta = [], [], [], []
    for fid, timestamp, user, *arrays in sample.iter_rows():
        if user in first:
            continue
        item, category, event, source = (np.asarray(x, dtype=np.int32) for x in arrays)
        if not category.size == event.size == source.size == min(item.size, PREFIX + CONTEXT):
            raise ValueError("Misaligned history arrays")
        blocked = set(item[PREFIX:])
        target = {}
        disputed = set()
        for i, cat, e in zip(item[:PREFIX], category[:PREFIX], event[:PREFIX]):
            if i <= 0 or i in blocked or not 1 <= cat <= N_CATEGORIES or not 1 <= e <= 10:
                continue
            if i in target:
                old_category, old_event = target[i]
                if cat != old_category:
                    disputed.add(i)
                target[i] = (cat, max(old_event, e))
            else:
                target[i] = (cat, e)
        pairs = [(cat, e) for i, (cat, e) in target.items() if i not in disputed]
        actual = np.asarray([cat for cat, e in pairs if e > 1], dtype=np.int32)
        if not actual.size:
            continue
        pool = [cat for cat, _ in pairs]
        drawn = np.random.default_rng(SEED ^ fid).choice(pool, len(actual), replace=False)
        x.append(context_features(category[PREFIX:], event[PREFIX:], source[PREFIX:]))
        y_high.append(np.bincount(actual, minlength=N_CATEGORIES + 1)[1:])
        y_all.append(np.bincount(drawn, minlength=N_CATEGORIES + 1)[1:])
        meta.append((fid, timestamp, user, len(category) - PREFIX, len(pool), len(actual)))
        first.add(user)
    x, y_high, y_all = np.stack(x), np.stack(y_high), np.stack(y_all)
    meta = pl.DataFrame(meta, schema=["feed_id", "timestamp", "user_id", "context", "pool", "target_count"],
                        orient="row")
    fit = meta["timestamp"].to_numpy() < TRAIN_END
    known = meta["user_id"].to_numpy()
    if (not fit.any() or fit.all() or len(np.unique(known)) != len(known)
            or np.isin(known, users["user_id"].to_numpy()).any()):
        raise ValueError("Production history users overlap between the randomized and chronological cohorts")
    if not np.array_equal(y_high.sum(axis=1), y_all.sum(axis=1)):
        raise ValueError("Matched controls must see the same number of target events per history")
    permuted = y_high.copy()
    rng = np.random.default_rng(SEED + 1)
    categories = np.column_stack((meta["target_count"].to_numpy(), np.minimum(meta["context"].to_numpy() // 32, 3)))
    for group in np.unique(categories[fit], axis=0):
        indices = np.flatnonzero(fit & (categories == group).all(1))
        if len(indices) > 1:
            order = rng.permutation(indices)
            permuted[order] = y_high[np.roll(order, 1)]
    return x, {"high": y_high, "all": y_all, "placebo": permuted}, meta, fit, len(sample)


def learn(x, labels, fit):
    y = labels[fit] / labels[fit].sum(axis=1, keepdims=True)
    train = lgb.Dataset(x[fit].reshape(-1, x.shape[-1]), label=y.ravel(), categorical_feature=[0])

    def listnet(pred, _):
        normalized = np.exp(log_softmax(pred.reshape(-1, N_CATEGORIES), axis=1))
        return (normalized - y).ravel(), (normalized * (1 - normalized)).clip(min=1e-6).ravel()

    return lgb.train(
        dict(objective=listnet, num_threads=3, seed=SEED, deterministic=True, force_col_wise=True,
             verbosity=-1, min_data_in_leaf=100, num_leaves=31, learning_rate=0.07, max_bin=127,
             lambda_l2=2),
        train, num_boost_round=ROUNDS,
    )


def forecast(model, x):
    return log_softmax(model.predict(x.reshape(-1, x.shape[-1])).reshape(-1, N_CATEGORIES), axis=1)


def paired_loss_gain(delta, users):
    stats = paired_bootstrap(delta, users)
    stats["delta_log_loss"] = stats.pop("delta_ndcg")
    return stats


def assess_pretext(x, targets, meta, fit):
    probs, models = {}, {}
    for arm in ARMS:
        print(f"Fit {arm} on {int(fit.sum())} histories", flush=True)
        models[arm] = learn(x, targets[arm], fit)
        probs[arm] = forecast(models[arm], x[~fit])
    y = targets["high"][~fit]
    y = y / y.sum(axis=1, keepdims=True)
    held_users = meta.filter(~fit)["user_id"].to_numpy()
    losses = {name: -(p * y).sum(axis=1) for name, p in probs.items()}
    priors = targets["high"][fit].sum(axis=0) + 1
    prior_loss = -(y * np.log(priors / priors.sum())).sum(axis=1)
    result = {
        "fit_histories": int(fit.sum()), "held_histories": int((~fit).sum()),
        "fit_max_timestamp": int(meta.filter(fit)["timestamp"].max()),
        "held_min_timestamp": int(meta.filter(~fit)["timestamp"].min()),
        "fit_target_events": int(targets["high"][fit].sum()),
        "held_target_events": int(targets["high"][~fit].sum()),
        "mean_target_size": float(meta["target_count"].mean()),
        "held_baskets_different_to_count_control": int((targets["high"][~fit] != targets["all"][~fit]).any(1).sum()),
        "fit_baskets_different_to_placebo": int((targets["high"][fit] != targets["placebo"][fit]).any(1).sum()),
        "held_category_log_loss": {"prior": float(prior_loss.mean()), **{a: float(v.mean()) for a, v in losses.items()}},
        "logloss_improvement": {arm: paired_loss_gain(losses[arm] - losses["high"], held_users)
                                for arm in ("all", "placebo")},
        "held_top3_target_mass": {
            arm: float(np.take_along_axis(y, np.argsort(p, axis=1)[:, -3:], axis=1).sum(axis=1).mean())
            for arm, p in probs.items()
        },
    }
    return models, result


def randomized_transfer(models):
    raw, candidates, event_types, ranking, official_fit = old.candidate_frame()
    held_users = set(raw.filter((pl.col("timestamp") > old.FIT_END) & (pl.col("user_id") > 0))["user_id"])
    fit = official_fit & ~np.isin(candidates["user_id"].to_numpy(), list(held_users))
    feed, item, target = (candidates[k].to_numpy() for k in (*old.KEYS, "target"))
    logits = old.temperature(feed, target, ranking, fit) * ranking
    groups, index = old.build_groups(raw, candidates, event_types, ranking, logits)
    hist = (
        pl.scan_parquet(sorted(old.DATA.glob("*.parquet")))
        .select("feed_id", *HISTORY[1:]).sort("feed_id").collect()
    )
    x = np.stack([context_features(*(np.asarray(v[:CONTEXT], dtype=np.int32) for v in values))
                  for values in hist.select(HISTORY[1:]).iter_rows()])
    group_cats = groups["category_id"].to_numpy()
    known = (group_cats > 0) & (group_cats <= N_CATEGORIES)
    anchors = np.searchsorted(hist["feed_id"].to_numpy(), groups["feed_id"].to_numpy())
    np.testing.assert_array_equal(hist["feed_id"].to_numpy()[anchors], groups["feed_id"].to_numpy())
    for arm in ARMS:
        prediction = forecast(models[arm], x)
        score = np.zeros(len(groups), dtype=np.float64)
        score[known] = prediction[anchors[known], group_cats[known] - 1] + np.log(N_CATEGORIES)
        groups = groups.with_columns(pl.Series(arm, score))

    common = [k for k in groups.columns if k.startswith("hist_") or k.split("_")[0] in old.NUMERIC]
    is_fit = (groups["timestamp"].to_numpy() <= old.FIT_END) & ~np.isin(groups["user_id"].to_numpy(), list(held_users))
    assert groups.filter(is_fit)["feed_id"].n_unique() == 7533
    options = {"common": common, **{arm: [*common, arm] for arm in ARMS}}
    offsets, extras = {}, {}
    for arm, inputs in options.items():
        offsets[arm], extra = old.train_groups(groups, inputs, is_fit)
        if arm in ARMS:
            extras[arm] = extra[arm]
    group_held = groups["timestamp"].to_numpy() > old.FIT_END
    group_ids = groups["feed_id"].to_numpy()[group_held]
    group_target = groups["clicks"].to_numpy()[group_held]
    starts, sizes, labels = old.group_arrays(group_ids, group_target)
    base_mass = groups["base_mass"].to_numpy()[group_held]

    held = raw.filter(pl.col("timestamp") > old.FIT_END).sort("feed_id")
    group = np.where(held["user_id"] > 0, held["user_id"], -held["feed_id"].to_numpy().astype(np.int64) - 1)
    f, i, y = feed[~official_fit], item[~official_fit], target[~official_fit]
    base = old.ordinal(f, i, logits[~official_fit])
    support = np.unique(f, return_counts=True)[1]
    identity, base_ndcg = old.per_feed_ndcg(f, y, base)
    assert np.array_equal(identity, held["feed_id"].to_numpy())
    sid = pl.read_parquet(SID).sort("feed_id")
    assert np.array_equal(sid["feed_id"].to_numpy(), identity)
    np.testing.assert_allclose(sid["r02"].to_numpy(), base_ndcg, atol=1e-12, rtol=0)
    active = (support >= 51) & (support <= 119)
    incumbent = np.where(active, sid["deployment_behavioral"].to_numpy(), base_ndcg)
    results, blends, loss = {"r02": base_ndcg}, {"incumbent": incumbent}, {}
    within = np.lexsort((base, candidates["category_id"].to_numpy()[~official_fit], f))
    for arm, adjustment in offsets.items():
        order = old.ordinal(f, i, (logits + adjustment[index])[~official_fit])
        check = np.lexsort((order, candidates["category_id"].to_numpy()[~official_fit], f))
        np.testing.assert_array_equal(check, within)
        results[arm] = old.per_feed_ndcg(f, y, order)[1]
        blend = old.per_feed_ndcg(f, y, (3 * base + order))[1]
        blends[arm] = np.where(active, incumbent, blend)
        logp = old.log_distribution((base_mass + adjustment[group_held]), starts, sizes)
        loss[arm] = -np.add.reduceat(logp * labels, starts)

    report = {"randomized_fit_feeds": int(groups.filter(is_fit)["feed_id"].n_unique()),
              "held_candidate_rows": int((~official_fit).sum()), "transfer_coefficients": extras}
    for name, mask in (("early", held["timestamp"].to_numpy() <= old.TUNE_END),
                       ("late", held["timestamp"].to_numpy() > old.TUNE_END)):
        report[name] = {
            "feeds": int(mask.sum()),
            "ndcg": {a: float(v[mask].mean()) for a, v in results.items()},
            "ndcg_preserve_sid": {a: float(v[mask].mean()) for a, v in blends.items()},
            "category_cross_entropy": {a: float(v[mask].mean()) for a, v in loss.items()},
            "high_category_loss_gain": {a: paired_loss_gain((v - loss["high"])[mask], group[mask])
                                        for a, v in loss.items() if a != "high"},
            "high_direct": {a: paired_bootstrap((results["high"] - v)[mask], group[mask])
                            for a, v in results.items() if a != "high"},
            "high_preserve_sid": {a: paired_bootstrap((blends["high"] - v)[mask], group[mask])
                                  for a, v in blends.items() if a != "high"},
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    x, targets, meta, fit, sampled = read_production(args.manifest)
    models, pretext = assess_pretext(x, targets, meta, fit)
    print(json.dumps(pretext), flush=True)
    report = {
        "input_manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "protocol_sha256": hashlib.sha256((HERE / "protocol.json").read_bytes()).hexdigest(),
        "production_rows_before_target_filter": sampled,
        "pretext": pretext,
        "randomized": randomized_transfer(models),
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["randomized"]), flush=True)


if __name__ == "__main__":
    main()
