"""Recover event age brackets from strictly aligned consecutive snapshots."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import ordinal, paired_bootstrap, per_feed_ndcg
from experiments.target_039.action_trajectory.measure import SEED, unit_vectors
from experiments.target_039.historical_choice_pairs.measure import INVENTORY, RANDOMIZED, SID, load_store
from experiments.target_039.new_signal.positive_regimes import (
    FIT_END, KEYS, R02, TUNE_END, design, load_frame, score_frame,
)
from experiments.target_039.strong_supervision.measure import objective

HERE = Path(__file__).resolve().parent
P_FIT_END = int(datetime(2026, 9, 15, tzinfo=timezone.utc).timestamp())
P_HELD_START = int(datetime(2026, 9, 17, tzinfo=timezone.utc).timestamp())
HOUR = 3600
CONTEXT = 64
HIST = ("history__item_id", "history__category_id", "history__event_type", "history__event_source")
INDEX = "item_id__embedding_idx"
ARMS = ("activity", "event", "elapsed_shuffle")
SETTINGS = dict(num_threads=3, deterministic=True, force_col_wise=True, verbosity=-1, seed=SEED)


def alignment(before, after, mode):
    prefix = before[:8]
    if len(prefix) != 8 or len({r[0] for r in prefix if r[0] > 0}) < 3:
        return None
    hits = [i for i in range(len(after) - 7) if after[i:i + 8] == prefix]
    if len(hits) != 1:
        return None
    offset = hits[0]
    old = after[offset:]
    if mode == "complete":
        return (offset, len(old)) if len(old) <= len(before) and old == before[:len(old)] else None
    overlap = 0
    for a, b in zip(old, before):
        if a != b:
            break
        overlap += 1
    return (offset, overlap) if overlap >= min(16, len(old)) else None


def history_width_and_activity(items):
    n = len(items)
    unique = np.unique(items[items > 0]).size
    return n, unique / max(n, 1)


def event_features(history, timestamp):
    item, cat, types, source = map(np.asarray, history)
    item, cat, types, source = (a[:CONTEXT] for a in (item, cat, types, source))
    length = len(item)
    if not length:
        return np.empty((0, 0), dtype=np.float32), np.empty((0, 0), dtype=np.float32)
    position = np.arange(length)
    constants = []
    for size in (8, 16, 32, CONTEXT):
        ids, classes, events = item[:size], cat[:size], types[:size]
        valid = ids > 0
        constants.extend((
            np.log1p(np.unique(ids[valid]).size),
            np.log1p(np.unique(classes[valid]).size),
            float((events > 1).mean()),
            float((classes[1:] != classes[:-1]).sum() / max(1, len(classes) - 1)),
        ))
    hour = (timestamp / HOUR) % 24 * (2 * np.pi / 24)
    constants.extend((np.log1p(len(history[0])), np.sin(hour), np.cos(hour)))
    base = np.column_stack((
        np.log1p(position), position / max(length - 1, 1),
        np.broadcast_to(constants, (length, len(constants))),
    )).astype(np.float32)
    local = []
    positions = np.arange(length)
    for vector in (item, cat, types, source):
        adjacent_prev = np.r_[False, vector[1:] == vector[:-1]]
        adjacent_next = np.r_[vector[1:] == vector[:-1], False]
        same = vector[:, None] == vector[None, :]
        local.extend((
            adjacent_prev, adjacent_next,
            ((position[:, None] > positions) & same).sum(1),
            ((position[:, None] < positions) & same).sum(1),
        ))
    more = np.column_stack((cat, types, source, *local)).astype(np.float32)
    return base, np.column_stack((base, more))


def production(paths, known, first_r, mode):
    late = pl.col("past_time") >= P_HELD_START
    if mode == "prefix":
        late = (pl.col("timestamp") >= P_HELD_START) & (pl.col("past_time") >= P_FIT_END)
    meta = (
        pl.scan_parquet(paths).select("feed_id", "timestamp", "user_id")
        .filter(pl.col("user_id") > 0)
        .join(known.lazy(), on="user_id", how="anti")
        .sort("user_id", "timestamp", "feed_id")
        .with_columns(pl.len().over("user_id", "timestamp").alias("collision"))
        .with_columns(
            pl.col("feed_id").shift().over("user_id").alias("past_feed"),
            pl.col("timestamp").shift().over("user_id").alias("past_time"),
            pl.col("collision").shift().over("user_id").alias("past_collision"),
        )
        .filter((pl.col("collision") == 1) & (pl.col("past_collision") == 1)
                & (pl.col("timestamp") - pl.col("past_time")).is_between(300, 72 * HOUR)
                & ((pl.col("timestamp") < P_FIT_END) | late))
        .select("feed_id", "timestamp", "user_id", "past_feed", "past_time").collect()
    )
    if meta["timestamp"].max() >= first_r:
        raise ValueError("Production brackets must predate randomized labels")
    wanted = pl.concat((meta["feed_id"], meta["past_feed"])).unique()
    observations = (
        pl.scan_parquet(paths).select("feed_id", "timestamp", "user_id", *HIST)
        .filter(pl.col("feed_id").is_in(wanted.implode())).collect()
    )
    if len(observations) != len(wanted) or observations["feed_id"].n_unique() != len(wanted):
        raise ValueError("Each snapshot key must match one raw history")
    history = {row[0]: row[1:] for row in observations.iter_rows()}
    accepted, base, full, targets, positions, user_taken = [], [], [], [], [], set()
    held_users = set(meta.filter(late)["user_id"])
    aligned = 0
    for fid, now, user, prior, before in meta.iter_rows():
        if user in user_taken or (now < P_FIT_END and user in held_users):
            continue
        old_time, old_user, *old = history[prior]
        new_time, new_user, *new = history[fid]
        if (old_time, old_user, new_time, new_user) != (before, user, now, user):
            raise ValueError("Wrong identity or chronology for a paired snapshot")
        old_rows, new_rows = list(zip(*old, strict=True)), list(zip(*new, strict=True))
        matched = alignment(old_rows, new_rows, mode)
        if matched is None:
            continue
        offset, overlap = matched
        aligned += 1
        length, activity = history_width_and_activity(np.asarray(new[0]))
        present = np.asarray(new[0][:CONTEXT]) > 0
        if mode == "prefix":
            old_set = set(old_rows)
            informative = np.arange(len(present)) < offset + overlap
            for pos, entry in enumerate(new_rows[:min(offset, CONTEXT)]):
                if entry in old_set:
                    informative[pos] = False
            present &= informative
        if present.sum() < 8:
            continue
        order, event = event_features(new, now)
        slot = np.flatnonzero(present)
        accepted.append((int(fid), int(user), int(now), int(now - before), length, activity, offset))
        base.append(order[present])
        full.append(event[present])
        positions.append(slot)
        targets.append(slot < offset)
        user_taken.add(user)
    frame = pl.DataFrame(accepted, orient="row",
                         schema=["feed_id", "user_id", "time", "gap", "history_len", "activity", "offset"])
    fit = frame["time"].to_numpy() < P_FIT_END
    if not fit.any() or fit.all() or len(frame) != frame["user_id"].n_unique():
        raise ValueError("Both chronological cohorts must have disjoint known users")
    return frame, fit, base, full, targets, positions, len(meta), aligned


def shuffle_gaps(frame, fit):
    time, length, activity, gap = (frame[k].to_numpy() for k in ("time", "history_len", "activity", "gap"))
    group = (time // (24 * HOUR) * 5 + np.digitize(length, [32, 64, 128, 192])) * 3 + np.digitize(activity, [0.55, 0.8])
    rng = np.random.default_rng(SEED)
    moved = gap.copy()
    for key in np.unique(group[fit]):
        rows = rng.permutation(np.flatnonzero(fit & (group == key)))
        moved[rows] = gap[np.roll(rows, 1)]
    return moved


def add_gap(features, gaps):
    full = np.concatenate(features)
    elapsed = np.repeat(np.log1p(gaps / HOUR), [len(x) for x in features])
    return np.column_stack((elapsed, full)).astype(np.float32)


def train_age(x, labels, widths):
    weight = np.repeat(1 / widths, widths)
    data = lgb.Dataset(x, label=labels, weight=weight)
    return lgb.train(
        {**SETTINGS, "objective": "binary", "learning_rate": 0.035, "num_leaves": 15,
         "min_data_in_leaf": 72, "lambda_l2": 2.0, "max_bin": 63,
         "monotone_constraints": [1, -1, *([0] * (x.shape[1] - 2))]},
        data, num_boost_round=96,
    )


def experiment(paths, known, first_r, mode):
    frame, fit, base, full, targets, positions, potential, aligned = production(paths, known, first_r, mode)
    gaps = frame["gap"].to_numpy()
    shuffled = shuffle_gaps(frame, fit)
    width = np.asarray([len(y) for y in targets])
    train = np.repeat(fit, width)
    y, slot = np.concatenate(targets), np.concatenate(positions)
    boundary_distance = abs(slot - np.repeat(frame["offset"].to_numpy(), width))
    matrices = {"activity": add_gap(base, gaps), "event": add_gap(full, gaps),
                "elapsed_shuffle": add_gap(full, shuffled)}
    models, loss, local = {}, {}, {}
    starts, held_width = np.r_[0, width[~fit].cumsum()[:-1]], width[~fit]
    close = boundary_distance[~train] <= 4
    per_history_close = np.add.reduceat(close, starts)
    supported = per_history_close > 0
    users = frame["user_id"].to_numpy()[~fit]
    for arm in ARMS:
        x = matrices[arm]
        print("Train", arm, int(train.sum()), flush=True)
        models[arm] = train_age(x[train], y[train], width[fit])
        p = models[arm].predict(x[~train], num_threads=3).clip(1e-7, 1 - 1e-7)
        log_loss = -np.where(y[~train], np.log(p), np.log1p(-p))
        loss[arm] = np.add.reduceat(log_loss, starts) / held_width
        local[arm] = (np.add.reduceat(log_loss * close, starts) / np.maximum(per_history_close, 1))[supported]

    def result(stats, clusters):
        output = {"log_loss": {arm: float(v.mean()) for arm, v in stats.items()}, "event_gain": {}}
        for control in ("activity", "elapsed_shuffle"):
            delta = paired_bootstrap(stats[control] - stats["event"], clusters)
            delta["delta_logloss"] = delta.pop("delta_ndcg")
            output["event_gain"][control] = delta
        return output

    return models, {
        "candidate_consecutive_pairs": potential, "strictly_aligned_considered": aligned,
        "fit_users": int(fit.sum()), "held_users": int((~fit).sum()),
        "fit_events": int(train.sum()), "held_events": int((~train).sum()),
        "fit_new_events": int(y[train].sum()), "held_new_events": int(y[~train].sum()),
        "held_has_new_event_users": int((frame.filter(~fit)["offset"] > 0).sum()),
        "fit_elapsed_changed": float((gaps[fit] != shuffled[fit]).mean()),
        "held_gap_hours_quantiles": (np.quantile(gaps[~fit], [.1, .5, .9]) / HOUR).tolist(),
        "held_all": result(loss, users), "held_near_boundary": result(local, users[supported]),
    }


def affinities(models):
    inputs = (
        pl.scan_parquet(sorted((RANDOMIZED / "impressions").glob("*.parquet")))
        .select("feed_id", "timestamp", "item_id", "target", "category_id", INDEX,
                *HIST, f"history__{INDEX}").sort("feed_id").collect()
    )
    store = load_store(RANDOMIZED)
    prepared = []
    for t, *history, history_indices in inputs.select("timestamp", *HIST, f"history__{INDEX}").iter_rows():
        base, full = event_features(history, t)
        prepared.append((base, full, np.asarray(history[1][:CONTEXT]), np.asarray(history_indices[:CONTEXT])))
    counts = np.asarray([len(a[0]) for a in prepared])
    boundaries = np.r_[0, counts.cumsum()]
    scores = {}
    for variant, names in ((0, ("activity",)), (1, ("event", "elapsed_shuffle"))):
        stacked = np.concatenate([a[variant] for a in prepared if len(a[variant])])
        raw = np.column_stack((np.full(len(stacked), np.log1p(8)), stacked)).astype(np.float32)
        for arm in names:
            scores[arm] = models[arm].predict(raw, num_threads=3)
        raw[:, 0] = np.log1p(24)
        for arm in names:
            scores[arm] = (scores[arm] + models[arm].predict(raw, num_threads=3)) / 2

    outputs = {"position": [], **{arm: [] for arm in ARMS}}
    for g, (cats, index) in enumerate(inputs.select("category_id", INDEX).iter_rows()):
        _, _, hist_cats, hist_idx = prepared[g]
        values = {arm: np.zeros((len(cats), 3), dtype=np.float32) for arm in outputs}
        if len(hist_idx):
            candidate = unit_vectors(store, index)
            history = unit_vectors(store, hist_idx)
            cosine = candidate @ history.T
            valid = np.any(history != 0, axis=1)
            same = (np.asarray(cats)[:, None] == hist_cats) & valid
            for arm in outputs:
                w = np.exp2(-np.arange(len(hist_idx)) / 12) if arm == "position" else scores[arm][boundaries[g]:boundaries[g+1]]
                w = w * valid
                support = (same * w).sum(axis=1)
                total = max(w.sum(), 1e-7)
                values[arm][:, 0] = (cosine @ w) / total
                values[arm][:, 1] = (cosine * same) @ w / support.clip(min=1e-7)
                values[arm][:, 2] = support / total
        for arm, value in values.items():
            outputs[arm].append(value)
    result = inputs.select(*KEYS, "target").explode("item_id", "target")
    return result.with_columns(
        pl.Series(f"{arm}_{k}", np.concatenate(blocks)[:, k])
        for arm, blocks in outputs.items() for k in range(3)
    ).sort(KEYS)


def randomized(models):
    frame, neural = load_frame()
    d = design(frame, neural)
    scores = affinities(models)
    if not frame.select(*KEYS, "target").equals(scores.select(*KEYS, "target")):
        raise ValueError("Randomized affinity keys or labels differ from the official data")
    origin = d["times"] <= FIT_END
    fit = origin & ~(np.isin(d["users"], d["users"][~origin]) & (d["users"] > 0))
    train, held = fit[d["row_group"]], (~origin)[d["row_group"]]
    y = d["candidate_labels"]
    widths = d["groups"][fit]
    if int(fit.sum()) != 7533 or int(held.sum()) != 662210:
        raise ValueError("Expected 7,533 fit feeds and exact hold coverage")
    starts = np.r_[0, widths.cumsum()[:-1]]
    target = y[train] / np.repeat(np.add.reduceat(y[train], starts), widths)
    base = d["anchor"]
    ref = score_frame(R02 / "ensemble-validation.parquet", frame.filter(held)).to_numpy()
    np.testing.assert_array_equal(ref, d["exact_r02"][held])
    keys = tuple(a[held] for a in d["keys"])
    feed, original = per_feed_ndcg(keys[0], y[held], ref)
    sid = pl.read_parquet(SID).sort("feed_id")
    np.testing.assert_array_equal(feed, sid["feed_id"].to_numpy())
    np.testing.assert_allclose(original, sid["r02"].to_numpy(), atol=1e-12, rtol=0)
    by_feed = d["groups"][~origin]
    active = (by_feed >= 51) & (by_feed <= 119)
    incumbent = np.where(active, sid["deployment_behavioral"].to_numpy(), original)
    report = {"incumbent": incumbent}
    settings = dict(
        **SETTINGS, objective=objective(base[train], target, starts, widths),
        num_leaves=15, min_data_in_leaf=256, max_bin=63, learning_rate=0.035, lambda_l2=6,
    )
    x = np.column_stack((d["matrix"], scores.select([f"position_{k}" for k in range(3)]))).astype(np.float32)
    for arm in ("common", *ARMS):
        print("Randomized", arm, flush=True)
        inputs = x if arm == "common" else np.column_stack(
            (x, scores.select([f"{arm}_{k}" for k in range(3)]))).astype(np.float32)
        model = lgb.train(settings, lgb.Dataset(inputs[train], label=np.zeros(train.sum())), num_boost_round=48)
        rank = ordinal(*keys, base[held] + model.predict(inputs[held], num_threads=3))
        _, ndcg = per_feed_ndcg(keys[0], y[held], ordinal(*keys, 3 * ref + rank))
        report[arm] = np.where(active, incumbent, ndcg)
    cutoff, users = d["times"][~origin] <= TUNE_END, d["users"][~origin]
    return {
        "fit_feeds": int(fit.sum()), "held_candidate_rows": int(held.sum()),
        "splits": {
            name: {"feeds": int(take.sum()), "ndcg": {a: float(x[take].mean()) for a, x in report.items()},
                   "event_vs": {a: paired_bootstrap((report["event"] - x)[take], users[take])
                                for a, x in report.items() if a != "event"}}
            for name, take in (("early", cutoff), ("late", ~cutoff))
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=INVENTORY)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--brackets-only", action="store_true")
    parser.add_argument("--alignment", choices=("complete", "prefix"), default="complete")
    args = parser.parse_args()
    paths = [v["path"] for _, v in sorted(json.loads(args.inventory.read_text()).items())]
    if len(set(paths)) != 62:
        raise ValueError("Expected the 62 verified official raw shards")
    meta = pl.scan_parquet(sorted((RANDOMIZED / "impressions").glob("*.parquet"))).select("timestamp", "user_id").collect()
    known = meta.filter(pl.col("user_id") > 0).select("user_id").unique()
    models, results = experiment(paths, known, meta["timestamp"].min(), args.alignment)
    print(json.dumps(results), flush=True)
    report = {
        "manifest_sha256": hashlib.sha256(args.inventory.read_bytes()).hexdigest(),
        "protocol_sha256": hashlib.sha256((HERE / (
            "protocol.json" if args.alignment == "complete" else "prefix-protocol.json"
        )).read_bytes()).hexdigest(),
        "production": results,
    }
    if not args.brackets_only:
        report["randomized"] = randomized(models)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
