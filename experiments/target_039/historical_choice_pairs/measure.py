"""Learn choices between two observed entries and verify transfer to exact r02 swaps."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.special import expit

from experiments.neural_fulltrain_20261117.compare import paired_bootstrap
from experiments.target_039.action_trajectory.measure import (
    CONTEXT, FIELDS, HORIZON, SEED, candidate_features, unit_vectors,
)
from experiments.target_039.category_mass import measure as original
from experiments.target_039.top_swap_fusion.measure import choose

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INVENTORY = Path("/tmp/avito-hindsight-expanded-039/inventory.json")
TRAIN = Path("/tmp/avito-ml-cup-2026/neural-raw/train/item_embeddings")
RANDOMIZED = Path("/tmp/avito-model-plan/real_val")
SID = ROOT / "solution/sid-next-item-20261118/per_feed.parquet"
FIT = int(datetime(2026, 9, 15, tzinfo=timezone.utc).timestamp())
HOLD = int(datetime(2026, 9, 17, tzinfo=timezone.utc).timestamp())
SIMILARITY = 0.85
ROUNDS = 96
ARMS = ("paired", "independent", "shuffled")
HIST = tuple(f"history__{name}" for name in FIELDS)
SETTINGS = dict(num_threads=3, seed=SEED, deterministic=True, force_col_wise=True, verbosity=-1,
                lambda_l2=4, learning_rate=0.045, num_leaves=23, min_data_in_leaf=96)


def load_store(directory):
    meta = json.loads((directory / "data.meta").read_text())
    return np.memmap(directory / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))


def entries(items, indices, category, event, source):
    by_item = defaultdict(list)
    for position, item in enumerate(items):
        if item > 0:
            by_item[item].append(position)
    first = {v[-1]: v for v in by_item.values()
             if HORIZON <= v[-1] < len(items) - 16 and event[v[-1]] == 1
             and indices[v[-1]] >= 0 and category[v[-1]] > 0}
    for newer, a in first.items():
        for older in range(newer + 1, newer + 5):
            b = first.get(older)
            if b is None or category[newer] != category[older] or source[newer] != source[older]:
                continue
            if older >= len(items) - 16 or any(newer <= z < older and event[z] > 1 for z in b):
                continue
            advance_a, advance_b = (
                any(newer - HORIZON <= z < newer and event[z] > 1 for z in observations)
                for observations in (a, b)
            )
            if advance_a != advance_b:
                yield newer, older, advance_a


def own_features(cats, vectors, hist):
    items, inds, category, event, source, past_vectors = hist
    features = candidate_features(cats, vectors, items, category, event, source, past_vectors)
    return np.column_stack((features, vectors))


def pair_features(left, right, x, vectors, similarity):
    own = x[np.column_stack((left, right))]
    endpoints = vectors[np.column_stack((left, right))]
    difference = (endpoints - endpoints[:, ::-1]).reshape(len(left), 2, 8, 16)
    local = np.sqrt(np.square(difference).sum(axis=-1))
    return own, np.concatenate((own, own[:, ::-1], local, np.tile(similarity[:, None, None], (1, 2, 1))), axis=-1)


def extract(sample, vectors):
    common, paired, records = [], [], []
    for fid, timestamp, user, *history in sample.iter_rows():
        items, inds, cats, types, source = map(np.asarray, history)
        if len({len(row) for row in (items, inds, cats, types, source)}) != 1:
            raise ValueError("Unaligned history arrays")
        proposals = list(entries(items, inds, cats, types, source))
        if not proposals:
            continue
        recent = unit_vectors(vectors, inds)
        a, b, label = np.asarray(proposals, dtype=np.int64).T
        cos = (recent[a] * recent[b]).sum(axis=-1)
        viable = np.flatnonzero(cos >= SIMILARITY)
        rng = np.random.default_rng(SEED ^ fid)
        selected = np.sort(rng.choice(viable, min(len(viable), 24), replace=False))
        for i in selected:
            e, k = a[i], b[i]
            past = slice(k + 1, k + 1 + CONTEXT)
            if items[e] in items[past] or items[k] in items[past]:
                raise ValueError("Candidate unexpectedly present before its first observed entry")
            x = own_features(cats[[e, k]], recent[[e, k]],
                             (items[past], inds[past], cats[past], types[past], source[past], recent[past]))
            plain, joint = pair_features(np.array([0]), np.array([1]), x, recent[[e, k]], cos[i:i + 1])
            common.append(plain[0])
            paired.append(joint[0])
            records.append((fid, timestamp, user, label[i], cats[e], source[e], k - e, cos[i]))
    meta = pl.DataFrame(records, orient="row",
                        schema=["feed_id", "timestamp", "user_id", "label", "cat", "source", "gap", "cos"])
    return meta, np.stack(common), np.stack(paired)


def balanced_indices(meta, selection):
    row = meta.with_row_index("row").filter(selection).with_columns(
        (pl.col("timestamp") // 86400).alias("day"),
        ((pl.col("cos") >= 0.93).cast(pl.Int8) + (pl.col("cos") >= 0.97).cast(pl.Int8)).alias("band"),
    )
    rng = np.random.default_rng(SEED)
    picked, shuffled = [], []
    for _, group in row.group_by("day", "cat", "source", "gap", "band", maintain_order=True):
        a = group.filter(pl.col("label") == 0)["row"].to_numpy()
        b = group.filter(pl.col("label") == 1)["row"].to_numpy()
        if not len(a) or not len(b):
            continue
        n = min(len(a), len(b))
        paired = np.r_[rng.choice(a, n, replace=False), rng.choice(b, n, replace=False)]
        labels = np.r_[np.zeros(n), np.ones(n)]
        picked.extend(paired.tolist())
        shuffled.extend(labels[rng.permutation(2 * n)].tolist())
    return np.asarray(picked, dtype=np.int64), np.asarray(shuffled, dtype=np.float32)


def learn(features, target):
    label = np.column_stack((target, 1 - target)).reshape(-1)
    weights = np.ones(len(target), dtype=np.float32)
    train = lgb.Dataset(features.reshape(-1, features.shape[-1]), label=label)

    def objective(logits, _):
        p = expit(logits[::2] - logits[1::2])
        grad = (p - target) * weights
        hess = np.maximum(p * (1 - p), 1e-6) * weights
        return np.column_stack((grad, -grad)).reshape(-1), np.repeat(hess, 2)

    return lgb.train({**SETTINGS, "objective": objective}, train, num_boost_round=ROUNDS)


def margin(model, x):
    if not len(x):
        return np.empty(0, dtype=np.float64)
    logits = model.predict(x.reshape(-1, x.shape[-1]), raw_score=True, num_threads=3)
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite pair forecast")
    return logits[::2] - logits[1::2]


def production(inventory, randomized_users, modulus):
    paths = [x["path"] for _, x in sorted(json.loads(inventory.read_text()).items())]
    if len(set(paths)) != 62:
        raise ValueError("Expected the verified local production cohort")
    sample = (
        pl.scan_parquet(paths)
        .filter((pl.col("feed_id") % modulus == 0) & (pl.col("user_id") > 0)
                & (pl.col(HIST[0]).list.len() >= 32)
                & ((pl.col("timestamp") < FIT) | (pl.col("timestamp") >= HOLD)))
        .select("feed_id", "timestamp", "user_id", *HIST)
        .join(randomized_users.lazy(), on="user_id", how="anti")
        .sort("timestamp", "feed_id").unique("user_id", keep="first", maintain_order=True).collect()
    )
    meta, independent, joint = extract(sample, load_store(TRAIN))
    time, users, outcomes = (meta[k].to_numpy() for k in ("timestamp", "user_id", "label"))
    fit, shuffled = balanced_indices(meta, time < FIT)
    held, _ = balanced_indices(meta, time >= HOLD)
    if (not len(fit) or not len(held) or np.intersect1d(users[fit], users[held]).size
            or np.intersect1d(users, randomized_users["user_id"].to_numpy()).size
            or outcomes[fit].mean() != 0.5 or outcomes[held].mean() != 0.5):
        raise ValueError("Pair balancing, chronology or known-user isolation failed")
    models, losses, accuracy = {}, {}, {}
    for name, x, y in (("paired", joint, outcomes[fit]), ("independent", independent, outcomes[fit]),
                       ("shuffled", joint, shuffled)):
        print(f"Production {name}, {len(fit)} pairs", flush=True)
        models[name] = learn(x[fit], y)
        score = margin(models[name], x[held])
        loss = np.logaddexp(0, -score * (2 * outcomes[held] - 1))
        losses[name] = loss
        accuracy[name] = float(((score * (2 * outcomes[held] - 1) > 0) + 0.5 * (score == 0)).mean())
    return models, {
        "sampled_users": len(sample), "before_balance_pairs": len(meta),
        "before_balance_later_win": float(outcomes.mean()),
        "fit_pairs": len(fit), "held_pairs": len(held), "fit_users": len(set(users[fit])),
        "held_users": len(set(users[held])), "fit_latest_timestamp": int(time[fit].max()),
        "held_earliest_timestamp": int(time[held].min()), "fit_label_shuffle_changed": float((shuffled != outcomes[fit]).mean()),
        "held_accuracy": accuracy, "held_logloss": {a: float(v.mean()) for a, v in losses.items()},
        "held_paired_logloss_gain": {a: loss_ci(v - losses["paired"], users[held])
                                    for a, v in losses.items() if a != "paired"},
    }


def loss_ci(delta, users):
    stats = paired_bootstrap(delta, users)
    stats["delta_logloss"] = stats.pop("delta_ndcg")
    return stats


def prepare_randomized():
    _, raw, _, baseline_fraction, _ = original.candidate_frame()
    path = sorted((RANDOMIZED / "impressions").glob("*.parquet"))
    context = (
        pl.scan_parquet(path)
        .select("feed_id", "timestamp", "user_id", *FIELDS[:3], "target",
                *[pl.col(key).list.head(CONTEXT) for key in HIST])
        .sort("feed_id").collect()
    )
    frame = context.drop(*HIST).explode(*FIELDS[:3], "target").sort(original.KEYS)
    keys = (*original.KEYS, "target", "timestamp", "user_id", "category_id")
    if not frame.select(keys).equals(raw.select(keys)):
        raise ValueError("Prepared and actual randomized candidates differ")
    return frame, raw, context, baseline_fraction


def transfer(models, frame, source, context, percentile):
    f, item, y = (frame[k].to_numpy() for k in (*original.KEYS, "target"))
    policy_cols = ("f1", "f2", "f3", "f4", "f5")
    numeric = source.select(policy_cols).to_numpy()
    rank = original.ordinal(f, item, percentile)
    ids, starts, sizes = np.unique(f, return_index=True, return_counts=True)
    if not np.array_equal(ids, context["feed_id"].to_numpy()):
        raise ValueError("Randomized feed metadata differ from raw sequence")
    ids, ndcg = original.per_feed_ndcg(f, y, rank)
    time, user = (context[k].to_numpy() for k in ("timestamp", "user_id"))
    fit = time <= original.FIT_END
    fit &= ~np.isin(user, user[(~fit) & (user > 0)])
    if int(fit.sum()) != 7533:
        raise ValueError("Expected exact randomized fit with known overlap removed")
    discount = 1 / np.log2(np.arange(sizes.max()) + 2)
    positives = np.add.reduceat(y, starts)
    ideal = discount.cumsum()[positives - 1]
    vec = load_store(RANDOMIZED)
    categories = frame["category_id"].to_numpy()
    embedding_indices = frame["item_id__embedding_idx"].to_numpy()
    pair_records, common_rows = [], []
    features = {"independent": [], "joint": []}
    for g, tup in enumerate(context.select(HIST).iter_rows()):
        a, count = starts[g], sizes[g]
        c = categories[a:a + count]
        k = int(np.argmax(rank[a:a + count]))
        item_vectors = unit_vectors(vec, embedding_indices[a:a + count])
        cosine = item_vectors @ item_vectors[k]
        opponent = np.flatnonzero((c == c[k]) & (np.arange(count) != k) & (cosine >= SIMILARITY))
        if not len(opponent):
            continue
        from_history = tuple(map(np.asarray, tup))
        x = own_features(c, item_vectors, (*from_history, unit_vectors(vec, from_history[1])))
        anchor = np.full(len(opponent), k, dtype=np.int32)
        own, joint = pair_features(opponent, anchor, x, item_vectors, cosine[opponent])
        features["independent"].append(own)
        features["joint"].append(joint)
        summary = own[:, :, :own.shape[-1] - item_vectors.shape[-1]]
        depth = count - rank[a + opponent]
        base_numeric = numeric[a + opponent]
        pair_records.append(np.column_stack((np.full(len(opponent), g), a + anchor, a + opponent, depth)))
        common_rows.append(np.column_stack((
            np.full(len(opponent), np.log1p(count)), np.log1p(depth), cosine[opponent],
            numeric[a + anchor], base_numeric, base_numeric - numeric[a + anchor],
            summary[:, 0], summary[:, 1], summary[:, 0] - summary[:, 1],
        )).astype(np.float32))
    owner, incumbent_idx, challenger_idx, depth = np.concatenate(pair_records).T.astype(np.int64)
    common = np.concatenate(common_rows)
    predictions = {}
    print("Randomized proposal scoring", len(common), flush=True)
    for feature, arms in (("independent", ("independent",)), ("joint", ("paired", "shuffled"))):
        values = np.concatenate(features.pop(feature))
        for arm in arms:
            predictions[arm] = margin(models[arm], values).astype(np.float32)
        del values

    weights = 1 / (np.bincount(owner, minlength=len(ids))[owner] * ideal[owner])
    outcome = y[challenger_idx].astype(np.int8) - y[incumbent_idx]
    impact = discount[0] - discount[depth]
    actual_gain = impact * outcome / ideal[owner]
    train = fit[owner]
    estimates = {}
    for arm in ("common", *ARMS):
        x = common if arm == "common" else np.column_stack((common, predictions[arm]))
        learner = lgb.train(
            {**SETTINGS, "objective": "regression", "num_leaves": 12, "min_data_in_leaf": 140, "lambda_l2": 10},
            lgb.Dataset(x[train], label=outcome[train], weight=weights[train]), num_boost_round=48,
        )
        estimates[arm] = learner.predict(x, num_threads=3)

    held = time > original.FIT_END
    sid = pl.read_parquet(SID).sort("feed_id")
    np.testing.assert_array_equal(sid["feed_id"].to_numpy(), ids[held])
    np.testing.assert_allclose(sid["r02"].to_numpy(), ndcg[held], atol=1e-12, rtol=0)
    gate = (sizes >= 51) & (sizes <= 119) & held
    sid_scores = ndcg.copy()
    sid_scores[gate] = sid["deployment_behavioral"].to_numpy()[gate[held]]
    deployed, raw_swaps, choices = {"incumbent": sid_scores}, {}, {}
    for arm, prediction in {**estimates, "oracle": outcome.astype(float),
                            "oracle_top3": np.where(depth < 3, outcome.astype(float), -np.inf)}.items():
        selections = choose(prediction * impact, owner, challenger_idx, len(ids))
        selected = selections >= 0
        take = selections[selected]
        order = rank.copy()
        left, right = incumbent_idx[take], challenger_idx[take]
        order[left], order[right] = rank[right], rank[left]
        full = original.per_feed_ndcg(f, y, order)[1]
        exact_gain = np.zeros(len(ids))
        exact_gain[selected] = actual_gain[take]
        np.testing.assert_allclose(full - ndcg, exact_gain, atol=1e-12, rtol=0)
        actual_active = selected & ~gate
        deployed[arm] = np.where(gate, sid_scores, full)
        raw_swaps[arm] = actual_active
        choices[arm] = np.where(gate, -1, selections)
    users = np.where(user > 0, user, -ids.astype(np.int64) - 1)
    return {
        "fit_feeds": int(fit.sum()), "fit_pairs": int(train.sum()),
        "fit_discordant": int((train & (outcome != 0)).sum()), "held_rows": int(sizes[held].sum()),
        "splits": {
            split: {
                "feeds": int(m.sum()), "proposals": int(m[owner].sum()),
                "groups_any_proposal": int(np.unique(owner[m[owner]]).size),
                "sid_preserving_means": {a: float(s[m].mean()) for a, s in deployed.items()},
                "sid_preserving_swaps": {a: int((k & m).sum()) for a, k in raw_swaps.items()},
                "paired_choice_differences": {a: int((m & (k != choices["paired"])).sum())
                                               for a, k in choices.items() if a != "paired"},
                "choice_sha256": {a: hashlib.sha256(k[m].astype("<i8").tobytes()).hexdigest()
                                  for a, k in choices.items()},
                "paired_vs": {a: paired_bootstrap((deployed["paired"] - s)[m], users[m])
                              for a, s in deployed.items() if a not in ("paired", "oracle", "oracle_top3")},
            }
            for split, m in (("early", held & (time <= original.TUNE_END)), ("late", time > original.TUNE_END))
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=INVENTORY)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modulus", type=int, default=13)
    args = parser.parse_args()
    frame, source, context, percentile = prepare_randomized()
    known = context.filter(pl.col("user_id") > 0).select("user_id").unique()
    models, history = production(args.inventory, known, args.modulus)
    print(json.dumps(history), flush=True)
    result = {
        "inventory_sha256": hashlib.sha256(args.inventory.read_bytes()).hexdigest(),
        "protocol_sha256": hashlib.sha256((HERE / "protocol.json").read_bytes()).hexdigest(),
        "production": history,
        "randomized": transfer(models, frame, source, context, percentile),
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["randomized"]), flush=True)


if __name__ == "__main__":
    main()
