"""Contrast two recorded positives and test reciprocal observed-choice transfer."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

from experiments.neural_fulltrain_20261117.compare import ordinal, paired_bootstrap, per_feed_ndcg
from experiments.target_039.action_trajectory.measure import SEED, unit_vectors
from experiments.target_039.category_mass import measure as ranking
from experiments.target_039.historical_choice_pairs.measure import INVENTORY, TRAIN, RANDOMIZED, SID, load_store
from experiments.target_039.new_signal.positive_regimes import design, load_frame, score_frame, R02
from experiments.target_039.strong_supervision.measure import objective

HERE = Path(__file__).resolve().parent
FIT_END = int(datetime(2026, 9, 15, tzinfo=timezone.utc).timestamp())
HOLD_START = int(datetime(2026, 9, 17, tzinfo=timezone.utc).timestamp())
WIDTH = 16
INDEX = "item_id__embedding_idx"
ITEMS = ("item_id", "category_id", "target", "pos", INDEX, "f1", "f2")
KEYS = ["feed_id", "item_id"]
ARMS = ("exact", "positive", "display", "shuffled")


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def production_frames(paths, known):
    return (
        pl.scan_parquet(paths)
        .filter((pl.col("user_id") > 0) & (pl.col("item_id").list.n_unique() == pl.col("item_id").list.len()))
        .join(known.lazy(), on="user_id", how="anti")
        .with_columns((pl.col("timestamp") // 86400).cast(pl.Int32).alias("day"),
                      pl.col("pos").list.max().alias("maxpos"))
        .with_columns(pl.when(pl.col("maxpos") < 30).then(pl.col("maxpos") - 2)
                      .otherwise(pl.col("maxpos")).alias("terminal"))
    )


def exact_records(production):
    keys = ["feed_id", "category_id"]
    source = (
        production.select(*keys, "timestamp", "day", "user_id", "terminal",
                          "item_id", INDEX, "pos", "target", "f2")
        .explode("category_id", "item_id", INDEX, "pos", "target", "f2")
        .filter((pl.col("category_id") > 0) & (pl.col("item_id") > 0) & (pl.col(INDEX) >= 0))
        .collect().lazy()
    )
    positive = source.filter(pl.col("target") == 1).select(
        *keys, "timestamp", "day", "user_id", "terminal", pl.col("item_id").alias("a"),
        pl.col(INDEX).alias("a_idx"), pl.col("pos").alias("pa"), (pl.col("f2") == 0).alias("zero_a"),
    )
    negative = source.filter(pl.col("target") == 0).select(
        *keys, pl.col("item_id").alias("b"), pl.col(INDEX).alias("b_idx"), pl.col("pos").alias("pb"),
        (pl.col("f2") == 0).alias("zero_b"),
    )
    key = ("day", "category_id", "lo", "hi")
    data = (
        positive.join(negative, on=keys, how="inner").filter(pl.col("a") != pl.col("b"))
        .with_columns(pl.min_horizontal("a", "b").alias("lo"), pl.max_horizontal("a", "b").alias("hi"),
                      (pl.col("a") < pl.col("b")).alias("orient"))
        .with_columns(((pl.col("pa") < pl.col("pb")) == pl.col("orient")).alias("lo_earlier"))
        .group_by(key)
        .agg(pl.struct("orient", "lo_earlier", "feed_id", "user_id", "timestamp", "pa", "pb",
                       "a_idx", "b_idx", "terminal", "zero_a", "zero_b").alias("seen"),
             pl.col("orient").n_unique().alias("sides"), pl.col("user_id").n_unique().alias("users"))
        .filter((pl.col("sides") == 2) & (pl.col("users") > 1)).sort(key).collect()
    )
    records = []
    for _, _, _, _, observations, _, _ in data.iter_rows():
        matches = []
        for x in observations:
            for z in observations:
                if (not x["orient"] or z["orient"] or x["user_id"] == z["user_id"]
                        or x["lo_earlier"] != z["lo_earlier"] or x["pa"] == x["terminal"] or z["pa"] == z["terminal"]):
                    continue
                depth = abs(x["pa"] - z["pb"]) + abs(x["pb"] - z["pa"])
                time_gap = abs(x["timestamp"] - z["timestamp"])
                branch_match = x["zero_a"] == z["zero_b"] and x["zero_b"] == z["zero_a"]
                matches.append((depth, time_gap, x["feed_id"], z["feed_id"], x, z, branch_match))
        if not matches:
            continue
        depth, _, a, b, x, z, branch = min(matches, key=lambda s: s[:4])
        records.append((max(x["timestamp"], z["timestamp"]), x["user_id"], z["user_id"], a, b,
                        x["a_idx"], x["b_idx"], z["b_idx"], z["a_idx"], depth, branch))
    return np.asarray(records, dtype=np.int64), len(data)


def vectors_for_exact(exact, production, store):
    chosen = pl.Series(np.unique(exact[:, 3:5]).astype(np.int32))
    user = (
        production.select("feed_id", "user_embedding").filter(pl.col("feed_id").is_in(chosen.implode()))
        .sort("feed_id").collect()
    )
    indices = np.searchsorted(user["feed_id"].to_numpy(), exact[:, 3:5])
    np.testing.assert_array_equal(user["feed_id"].to_numpy()[indices], exact[:, 3:5])
    embedding = unit(user["user_embedding"].list.to_array(128).to_numpy().astype(np.float32))[indices]
    first = unit_vectors(store, exact[:, 5:7])
    second = unit_vectors(store, exact[:, 7:9])
    stable = ((first * second).sum(axis=-1) >= 0.999).all(axis=1)
    return exact[stable], embedding[stable], unit(first[stable] + second[stable])


def candidates_for_exchange(production, store, users_to_leave_out, modulus):
    cols = ("feed_id", "user_id", "timestamp", "day", "terminal", "user_embedding", *ITEMS)
    selected = (
        production.filter((pl.col("feed_id") % modulus == 0) & (pl.col("timestamp") < FIT_END)
                          & ~pl.col("user_id").is_in(pl.Series(users_to_leave_out, dtype=pl.Int32).implode()))
        .select(*cols).sort("timestamp", "feed_id").unique("user_id", keep="first", maintain_order=True).collect()
    )
    groups = defaultdict(list)
    users, true, display = [], [], []
    attr = []
    for fid, uid, stamp, day, terminal, user, *arrays in selected.iter_rows():
        item, cats, target, pos, index, f1, f2 = map(np.asarray, arrays)
        size = len(item)
        valid = (index >= 0) & (item > 0) & (cats > 0)
        if not any(user):
            continue
        for a in np.flatnonzero(valid & (target == 1) & (pos != terminal)):
            b = np.flatnonzero(valid & (target == 0) & (cats == cats[a]) & (pos <= pos[a])
                               & ((pos[a] - pos) <= 8) & ((f2 == 0) == (f2[a] == 0))
                               & (np.abs(f1 - f1[a]) <= 0.15))
            if not len(b):
                continue
            vec = unit_vectors(store, index[np.r_[a, b]])
            cosine = vec[1:] @ vec[0]
            if cosine.max() < 0.65:
                continue
            best = np.lexsort((item[b], -cosine))[0]
            key = day, cats[a], int(pos[a] // 8), int(size > 50) + int(size >= 120), f2[a] == 0, min(int(target.sum()), 3)
            groups[key].append(len(users))
            users.append(np.asarray(user, dtype=np.float32))
            true.append(vec[0])
            display.append(vec[best + 1])
            attr.append((uid, fid, stamp, float(cosine[best])))
            break
    return unit(np.stack(users)), np.stack(true), np.stack(display), groups, np.asarray(attr)


def matched_exchange(production, store, remove, modulus):
    u, v, c, groups, metadata = candidates_for_exchange(production, store, remove, modulus)
    rng = np.random.default_rng(SEED)
    selected = []
    for key in sorted(groups):
        group = rng.permutation(groups[key])
        used = np.zeros(len(group), dtype=bool)
        for left in range(len(group)):
            if used[left]:
                continue
            options = np.flatnonzero(~used[left+1:left+65]) + left + 1
            if not len(options):
                continue
            a, b = group[left], group[options]
            sim_u, sim_v, sim_c = u[b] @ u[a], v[b] @ v[a], c[b] @ c[a]
            eligible = (sim_u >= 0.6) & (sim_v >= 0.65) & (sim_c >= 0.65) & (np.abs(sim_v - sim_c) <= 0.10)
            if not eligible.any():
                continue
            j = np.argmax(np.where(eligible, sim_u + np.minimum(sim_v, sim_c), -np.inf))
            used[[left, options[j]]] = True
            selected.append((a, b[j]))
    ix = np.asarray(selected, dtype=np.int64)
    if len(ix) < 100 or len(np.unique(ix)) != ix.size:
        raise ValueError("Insufficient independent matched positive exchange pairs")
    stats = {
        "anchor_feed_modulus": modulus, "eligible_anchors": len(u), "pairs": len(ix),
        "median_user_cos": float(np.median(np.sum(u[ix[:, 0]] * u[ix[:, 1]], axis=1))),
        "median_positive_item_cos": float(np.median(np.sum(v[ix[:, 0]] * v[ix[:, 1]], axis=1))),
        "median_display_item_cos": float(np.median(np.sum(c[ix[:, 0]] * c[ix[:, 1]], axis=1))),
        "median_control_to_own_positive_cos": float(np.median(metadata[ix.ravel(), 3])),
        "fit_latest_timestamp": int(metadata[ix.ravel(), 2].max()),
    }
    return u[ix], v[ix], c[ix], stats


def axes(x):
    rows = x.reshape(-1, x.shape[-1]).astype(np.float64)
    return np.linalg.eigh(rows.T @ rows)[1][:, -WIDTH:]


def interaction(u, v, ua, va):
    du, dv = u[:, 0] - u[:, 1], v[:, 0] - v[:, 1]
    ordinary = (du * dv).sum(axis=1)
    product = np.einsum("ni,nj->nij", du @ ua, dv @ va).reshape(len(u), -1)
    return ordinary, product


def logistic(x):
    scale = x.std(axis=0).clip(min=0.001)
    x = x / scale

    def fun(coef):
        margin = x @ coef
        value = np.logaddexp(0, -margin).mean() + 0.035 * (coef @ coef) / 2
        return value, -(x.T @ expit(-margin)) / len(x) + 0.035 * coef

    result = minimize(fun, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(str(result.message))
    return result.x / scale


def pretrain(paths, known, store, modulus):
    data = production_frames(paths, known)
    exact, inventory_count = exact_records(data)
    exact, ur, vr = vectors_for_exact(exact, data, store)
    held = exact[:, 0] >= HOLD_START
    exclude = np.unique(exact[held, 1:3])
    fit = (exact[:, 0] < FIT_END) & ~np.isin(exact[:, 1:3], exclude).any(axis=1)
    us, pos, shown, sample = matched_exchange(data, store, exclude, modulus)
    ua, va = axes(us), axes(np.concatenate((pos, shown)))
    baseline, design = interaction(ur, vr, ua, va)
    coefficient = logistic(baseline[fit, None]).item()
    true_cos, true_design = interaction(us, pos, ua, va)
    shown_cos, shown_design = interaction(us, shown, ua, va)
    real = np.column_stack((true_cos, true_design))
    placebo = np.ones(len(real))
    rng = np.random.default_rng(SEED)
    placebo[rng.permutation(len(placebo))[:len(placebo)//2]] = -1
    models = {
        "exact": logistic(np.column_stack((baseline[fit], design[fit]))),
        "positive": logistic(real),
        "display": logistic(np.column_stack((shown_cos, shown_design))),
        "shuffled": logistic(real * placebo[:, None]),
    }
    x = np.column_stack((baseline, design))
    forecasts = {"cosine": coefficient * baseline, **{name: x @ beta for name, beta in models.items()}}
    results = {}
    for name, use in (("main", held), ("same_f2_branch", held & (exact[:, 10] > 0)),
                      ("position_drift_le8", held & (exact[:, 9] <= 8)),
                      ("same_f2_branch_and_position_drift_le8", held & (exact[:, 10] > 0) & (exact[:, 9] <= 8))):
        result = {"pairs": int(use.sum()),
                  "accuracy": {arm: float((x[use] > 0).mean()) for arm, x in forecasts.items()},
                  "logloss": {arm: float(np.logaddexp(0, -x[use]).mean()) for arm, x in forecasts.items()}}
        results[name] = result
    # Treat any pairs sharing either known user as a single dependent component.
    groups = {}

    def root(node):
        while groups.get(node, node) != node:
            node = groups[node]
        return node

    for a, b in exact[held, 1:3]:
        groups[root(a)] = root(b)
    clusters = np.asarray([root(a) for a in exact[held, 1]])
    losses = {arm: np.logaddexp(0, -scores[held]) for arm, scores in forecasts.items()}
    contrasts = {}
    for control in ("cosine", "display", "shuffled", "exact"):
        stats = paired_bootstrap(losses[control] - losses["positive"], clusters)
        stats["delta_logloss"] = stats.pop("delta_ndcg")
        contrasts[control] = stats
    return ua, va, models, {
        "reciprocal_pairs_any_order": inventory_count, "same_order_no_tail_same_day": len(exact),
        "exact_fit_pairs": int(fit.sum()), "exact_held_pairs": int(held.sum()),
        "known_held_users": len(exclude), "exact_fit_latest": int(exact[fit, 0].max()),
        "matched_exchange": sample, "held": results, "positive_vs": contrasts,
    }


def randomized_features(frame, ua, va, models):
    source = (
        pl.scan_parquet(sorted((RANDOMIZED / "impressions").glob("*.parquet")))
        .select("feed_id", "user_embedding", "item_id", INDEX, "target").sort("feed_id").collect()
    )
    user = unit(source["user_embedding"].list.to_array(128).to_numpy().astype(np.float32))
    rows = source.drop("user_embedding").explode("item_id", INDEX, "target").sort(KEYS)
    if not rows.select(*KEYS, "target").equals(frame.select(*KEYS, "target")):
        raise ValueError("Expected exact raw randomized candidate keys and marks")
    fid, _, sizes = np.unique(rows["feed_id"].to_numpy(), return_index=True, return_counts=True)
    np.testing.assert_array_equal(fid, source["feed_id"].to_numpy())
    group = np.repeat(np.arange(len(user)), sizes)
    indices = rows[INDEX].to_numpy()
    store = load_store(RANDOMIZED)
    u_small = user @ ua
    output = np.empty((len(frame), len(models)), dtype=np.float32)
    mapped = {arm: u_small @ coef[1:].reshape(WIDTH, WIDTH) for arm, coef in models.items()}
    for start in range(0, len(frame), 16384):
        take = slice(start, start + 16384)
        x = unit_vectors(store, indices[take])
        z = x @ va
        row_group = group[take]
        cosine = np.einsum("ij,ij->i", user[row_group], x)
        for col, (arm, coeffs) in enumerate(models.items()):
            output[take, col] = coeffs[0] * cosine + np.einsum("ij,ij->i", mapped[arm][row_group], z)
    return output


def readout(ua, va, models):
    frame, nn = load_frame()
    d = design(frame, nn)
    features = randomized_features(frame, ua, va, models)
    available = d["times"] <= ranking.FIT_END
    fit = available & ~(np.isin(d["users"], d["users"][~available]) & (d["users"] > 0))
    observed = fit[d["row_group"]]
    held = (~available)[d["row_group"]]
    if int(fit.sum()) != 7533 or int(held.sum()) != 662210:
        raise ValueError("Unexpected official fit or held coverage")
    keys = tuple(k[held] for k in d["keys"])
    raw = score_frame(R02 / "ensemble-validation.parquet", frame.filter(held)).to_numpy()
    np.testing.assert_array_equal(raw, d["exact_r02"][held])
    sizes = d["groups"][fit]
    starts = np.r_[0, sizes.cumsum()[:-1]]
    y = d["candidate_labels"]
    target = y[observed] / np.repeat(np.add.reduceat(y[observed], starts), sizes)
    anchor = d["anchor"]
    settings = dict(
        objective=objective(anchor[observed], target, starts, sizes), num_leaves=15, min_data_in_leaf=256,
        learning_rate=0.035, lambda_l2=6.0, max_bin=63, num_threads=3, deterministic=True,
        force_col_wise=True, seed=SEED, metric="None", verbosity=-1,
    )
    source = (
        pl.scan_parquet(sorted((RANDOMIZED / "impressions").glob("*.parquet")))
        .select(*KEYS, "f1", "f2", "f3", "f4", "f5").explode("item_id", "f1", "f2", "f3", "f4", "f5")
        .sort(KEYS).collect()
    )
    np.testing.assert_array_equal(source.select(KEYS).to_numpy(), frame.select(KEYS).to_numpy())
    common = np.column_stack((d["matrix"], source.select("f1", "f2", "f3", "f4", "f5").to_numpy())).astype(np.float32)
    fid, r02 = per_feed_ndcg(keys[0], y[held], raw)
    sid = pl.read_parquet(SID).sort("feed_id")
    np.testing.assert_array_equal(fid, sid["feed_id"].to_numpy())
    np.testing.assert_allclose(r02, sid["r02"].to_numpy(), atol=1e-12, rtol=0)
    protected = (d["groups"][~available] >= 51) & (d["groups"][~available] <= 119)
    baseline = np.where(protected, sid["deployment_behavioral"].to_numpy(), r02)
    outcomes, direct = {"incumbent": baseline}, {"incumbent": baseline}
    for offset, arm in enumerate(("common", *models)):
        print("Randomized", arm, flush=True)
        x = common if arm == "common" else np.column_stack((common, features[:, offset - 1]))
        dataset = lgb.Dataset(x[observed], label=np.zeros(int(observed.sum()), dtype=np.float32))
        fitted = lgb.train(settings, dataset, num_boost_round=48)
        score = anchor[held] + fitted.predict(x[held], num_threads=3)
        corrected = ordinal(*keys, score)
        values = per_feed_ndcg(keys[0], y[held], 3 * raw + corrected)[1]
        outcomes[arm] = np.where(protected, baseline, values)
        direct[arm] = np.where(protected, baseline, per_feed_ndcg(keys[0], y[held], corrected)[1])
    times, clusters = d["times"][~available], d["users"][~available]
    return {
        "fit_feeds": int(fit.sum()), "held_candidates": int(held.sum()),
        "splits": {
            name: {
                "feeds": int(take.sum()),
                "ndcg": {a: float(x[take].mean()) for a, x in outcomes.items()},
                "direct_ndcg": {a: float(x[take].mean()) for a, x in direct.items()},
                "positive_vs": {a: paired_bootstrap((outcomes["positive"] - x)[take], clusters[take])
                                for a, x in outcomes.items() if a != "positive"},
            }
            for name, take in (("early", times <= ranking.TUNE_END), ("late", times > ranking.TUNE_END))
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=INVENTORY)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--anchor-modulus", type=int, default=1)
    args = parser.parse_args()
    if args.anchor_modulus < 1:
        parser.error("The anchor modulus must be at least 1")
    paths = [v["path"] for _, v in sorted(json.loads(args.inventory.read_text()).items())]
    if len(set(paths)) != 62:
        raise ValueError("Expected 62 verified production shards")
    known = (
        pl.scan_parquet(sorted((RANDOMIZED / "impressions").glob("*.parquet")))
        .filter(pl.col("user_id") > 0).select("user_id").unique().collect()
    )
    ua, va, models, stats = pretrain(paths, known, load_store(TRAIN), args.anchor_modulus)
    print(json.dumps(stats), flush=True)
    result = {
        "manifest_sha256": hashlib.sha256(args.inventory.read_bytes()).hexdigest(),
        "protocol_sha256": hashlib.sha256((HERE / "protocol.json").read_bytes()).hexdigest(),
        "production": stats, "validation": readout(ua, va, models),
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
