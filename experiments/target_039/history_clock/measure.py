"""Calibrate a history event horizon from real elapsed time between released snapshots."""
import argparse
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.target_039.new_signal.positive_regimes import (
    FIT_END,
    KEYS,
    R02,
    TUNE_END,
    design,
    load_frame,
    ordinal,
    per_feed_ndcg,
    score_frame,
)
from experiments.target_039.retrieval.measure import (
    VAL,
    item_vectors,
    load_vectors,
    paired_statistics,
)
from experiments.target_039.strong_supervision.measure import objective

HISTORY = ["history__item_id", "history__category_id"]
IDX = "item_id__embedding_idx"
HX = "history__item_id__embedding_idx"
CUT = 1789257600  # 2026-09-13 00:00 UTC
SEED = 62159
HOUR = 3600
MAX_HISTORY = 128


def signature(ids, cats):
    ids = np.asarray(ids, dtype=np.int64)
    cats = np.asarray(cats, dtype=np.int32)
    counts = []
    frac = []
    categories = []
    for n in (8, 32, 128, 256):
        cut = ids[:n]
        valid = cut > 0
        unique = len(np.unique(cut[valid]))
        counts.append(np.log1p(unique))
        frac.append(unique / max(1, valid.sum()))
        categories.append(np.log1p(len(np.unique(cats[:n][valid]))))
    recent = cats[:128]
    most = float(np.max(np.bincount(recent.clip(0, 63))) / len(recent)) if len(recent) else 0.0
    switch = np.mean(recent[1:] != recent[:-1]) if len(recent) > 1 else 0.0
    repeat = np.mean(ids[1:] == ids[:-1]) if len(ids) > 1 else 0.0
    windows = [len(np.unique(ids[a:a + 16])) / 16 for a in range(0, min(64, len(ids)), 16)]
    return [
        np.log1p(len(ids)),
        *counts,
        *frac,
        *categories,
        most,
        switch,
        repeat,
        np.std(windows) if windows else 0.0,
    ]


def anchor(before, after):
    key = before[:8]
    if len(key) != 8 or len({item for item, _ in key if item > 0}) < 3:
        return None
    hits = [i for i in range(len(after) - 7) if after[i:i + 8] == key]
    return hits[0] if len(hits) == 1 else None


def production(manifest, members, r_users, r_min):
    files = [v["path"] for v in json.loads(manifest.read_text()).values()]
    if len(files) != 62 or len(set(files)) != 62:
        raise ValueError("Expected cached subset of 62 verified production shards")
    columns = ["prior_feed", "later_feed", "user_id", "prior_ts", "later_ts"]
    pairs = (
        pl.read_parquet(members, columns=columns)
        .filter((pl.col("later_ts") - pl.col("prior_ts")).is_between(600, 86400))
        .filter(~pl.col("user_id").is_in(r_users.implode()))
    )
    keys = pl.concat([pairs["prior_feed"], pairs["later_feed"]]).unique()
    selected = (
        pl.scan_parquet(files)
        .select("feed_id", *HISTORY, "user_id", "timestamp")
        .filter(pl.col("feed_id").is_in(keys.implode()))
        .collect()
    )
    if len(selected) != len(keys) or selected["feed_id"].n_unique() != len(keys):
        raise ValueError("Expected one production history per requested feed")
    histories = {
        feed: (ids, cats, user, ts) for feed, ids, cats, user, ts in selected.iter_rows()
    }
    x, y, gap, ts, when_end, users = [], [], [], [], [], []
    for before, after, user, early, later in pairs.iter_rows():
        old_ids, old_cats, old_user, old_ts = histories[before]
        new_ids, new_cats, new_user, new_ts = histories[after]
        if (old_user, old_ts, new_user, new_ts) != (user, early, user, later):
            raise ValueError("Mismatched chronological snapshot metadata")
        one = list(zip(old_ids, old_cats, strict=True))
        two = list(zip(new_ids, new_cats, strict=True))
        offset = anchor(one, two)
        if offset is None:
            continue
        novel = {item for item in new_ids[:offset] if item > 0} - set(old_ids)
        x.append(signature(old_ids, old_cats))
        y.append(len(novel))
        gap.append((later - early) / HOUR)
        ts.append(early)
        when_end.append(later)
        users.append(user)
    x, y, gap, ts, when_end, users = map(np.asarray, (x, y, gap, ts, when_end, users))
    if when_end.max() >= r_min:
        raise ValueError("Production pairs cross the R chronology")
    hold = ts >= CUT
    fit = (when_end < CUT) & ~np.isin(users, users[hold])
    mu, sd = x[fit].mean(0), x[fit].std(0).clip(.03)

    def regress(features):
        features = np.column_stack((np.ones(len(features)), features))
        a = features[fit]
        ridge = np.r_[0, np.full(a.shape[1] - 1, .02)]
        y_fit = y[fit]
        hours = gap[fit]

        def loss(weight):
            log_rate = a @ weight
            bounded = np.clip(log_rate, -50, 50)
            expected = hours * np.exp(bounded)
            delta = (expected - y_fit) * (log_rate == bounded)
            return (
                np.mean(expected - y_fit * bounded) + .5 * ridge @ (weight ** 2),
                a.T @ delta / len(expected) + ridge * weight,
            )
        initial = np.r_[np.log(y_fit.sum() / hours.sum()), np.zeros(len(ridge) - 1)]
        fitted = minimize(loss, initial, jac=True, method="L-BFGS-B")
        if not fitted.success:
            raise ValueError("P tempo model did not converge")
        return fitted.x

    features = (x - mu) / sd
    model = regress(features)
    base_model = regress(features[:, :5])
    simple = np.full(len(x), y[fit].sum() / gap[fit].sum())
    predictions = {
        "population": simple,
        "counts": np.exp(base_model[0] + features[:, :5] @ base_model[1:]),
        "tempo": np.exp(model[0] + features @ model[1:]),
    }
    held = {}
    for name, rate in predictions.items():
        expected = rate[hold] * gap[hold]
        held[name] = float((expected - y[hold] * np.log(np.maximum(expected, 1e-9))).mean())
    report = {
        "initial_eligible_pairs": pairs.height,
        "aligned_pairs": len(y),
        "fit_pairs": int(fit.sum()),
        "hold_pairs": int(hold.sum()),
        "fit_users": int(np.unique(users[fit]).size),
        "hold_users": int(np.unique(users[hold]).size),
        "hold_median_hours": float(np.median(gap[hold])),
        "hold_median_novel": float(np.median(y[hold])),
        "hold_prediction_mean": float(predictions["tempo"][hold].mean()),
        "held_poisson_nll_without_constant": held,
    }
    for name in ("population", "counts"):
        r = predictions["tempo"][hold] * gap[hold]
        b = predictions[name][hold] * gap[hold]
        q = r - b - y[hold] * np.log(r / b)
        uid, inv = np.unique(users[hold], return_inverse=True)
        sizes = np.bincount(inv)
        losses = np.bincount(inv, weights=q)
        rng = np.random.default_rng(SEED)
        sim = []
        for _ in range(2000):
            take = rng.integers(0, len(uid), len(uid))
            sim.append(losses[take].sum() / sizes[take].sum())
        report[f"tempo_minus_{name}"] = {
            "delta": float(q.mean()),
            "ci95": np.quantile(sim, [.025, .975]).tolist(),
        }
    return mu, sd, model, report


def placebo_horizon(half, features, user, timestamp):
    bin_length = np.digitize(features[:, 0], np.log1p([16, 48, 96, 192]))
    bin_repeat = np.digitize(features[:, 7], [.5, .8])
    bin_concentration = np.digitize(features[:, -4], [.35, .60, .8])
    wave = (timestamp > FIT_END).astype(np.int32) + (timestamp > TUNE_END)
    stratum = (((wave * 5 + bin_length) * 3 + bin_repeat) * 4 + bin_concentration)
    identity = np.where(user > 0, user, -np.arange(len(user)) - 1)
    donor = np.arange(len(user))
    rng = np.random.default_rng(SEED)
    for key in np.unique(stratum):
        keep = np.flatnonzero(stratum == key)
        order = np.lexsort((rng.random(len(keep)), identity[keep]))
        rows = keep[order]
        user_offsets = np.flatnonzero(np.diff(identity[rows])) + 1
        max_same = np.diff(np.r_[0, user_offsets, len(rows)]).max()
        if max_same * 2 <= len(rows):
            donor[rows] = np.roll(rows, max_same)
    active = identity != identity[donor]
    return half[donor], active


def read_r(frame):
    cols = ["item_id", "category_id", IDX, "target"]
    r = (
        pl.scan_parquet(sorted((VAL / "impressions").glob("*.parquet")))
        .select("feed_id", "user_id", "timestamp", *cols, *HISTORY, HX)
        .sort("feed_id")
        .collect()
    )
    official = r.select("feed_id", *cols).explode(cols).sort(KEYS)
    focal = [*KEYS, "target"]
    if not official.select(focal).equals(frame.select(focal)):
        raise ValueError("Wrong R candidates or labels")
    return r


def r_features(r, model):
    stats = np.asarray([signature(ids, cats) for ids, cats in r.select(HISTORY).iter_rows()])
    mu, sd, weights = model
    nominal = 4.0 + np.clip(6 * np.exp(weights[0] + ((stats - mu) / sd) @ weights[1:]), 0, 40)
    user = r["user_id"].to_numpy()
    ts = r["timestamp"].to_numpy()
    ref = float(np.median(nominal[ts <= FIT_END]))
    fake, support = placebo_horizon(nominal, stats, user, ts)
    half = np.column_stack((
        np.full(len(r), ref), np.where(support, nominal, ref), np.where(support, fake, ref),
    ))
    size = int(r["item_id"].list.len().sum())
    values = np.zeros((size, 9), np.float32)
    effective = np.zeros(size, bool)
    vectors = load_vectors(VAL)
    current = 0
    selected = r.select("item_id", "category_id", IDX, *HISTORY, HX)
    for row, columns in enumerate(selected.iter_rows()):
        ids, cat, idx, hist, hcat, hidx = map(np.asarray, columns)
        n = len(ids)
        p = np.flatnonzero(hist[:MAX_HISTORY] > 0)
        if len(p):
            _, uniq = np.unique(hist[p], return_index=True)
            p = p[np.sort(uniq)]
            w = 2 ** (-p[:, None] / half[row])
            is_cat = hcat[p, None] == cat[None, :]
            hv = item_vectors(hidx[p], hist[p], vectors)
            cv = item_vectors(idx, ids, vectors)
            cosine = hv @ cv.T
            ok = hv.any(1).astype(np.float32)
            seen = is_cat.T @ (w * ok[:, None])
            cat_score = is_cat.T @ w / w.sum(0)
            pooled = cosine.T @ (w * ok[:, None]) / (w.T @ ok).clip(min=1e-7)
            angle = (cosine * is_cat).T @ w / seen.clip(min=1e-7)
            values[current:current + n] = np.stack((cat_score, pooled, angle), axis=2).reshape(n, 9)
            effective[current:current + n] = support[row]
        current += n
    keys = r.select("feed_id", "item_id").explode("item_id")
    features = [pl.Series(f"f{i}", values[:, i]) for i in range(9)]
    values = keys.with_columns(*features, pl.Series("active", effective)).sort(KEYS)
    return values, {
        "fixed_halflife": ref,
        "fit_halflife_percentiles": np.quantile(nominal[ts <= FIT_END], [.1, .5, .9]).tolist(),
        "late_halflife_percentiles": np.quantile(nominal[ts > TUNE_END], [.1, .5, .9]).tolist(),
        "all_feed_control_support": float(support.mean()),
    }


def ranking(frame, design_data, features):
    times = design_data["times"]
    user = design_data["users"]
    old = times <= FIT_END
    fit_feed = old & ~np.isin(user, user[~old & (user > 0)])
    fit = fit_feed[design_data["row_group"]]
    hold = (~old)[design_data["row_group"]]
    n = design_data["groups"]
    labels = design_data["candidate_labels"]
    sizes = n[fit_feed]
    first = np.r_[0, sizes.cumsum()[:-1]]
    target = labels[fit] / np.repeat(np.add.reduceat(labels[fit], first), sizes)
    x = design_data["matrix"]
    anchor = design_data["anchor"]
    combined = features.select([f"f{i}" for i in range(9)]).to_numpy()
    supported = features["active"].to_numpy()
    params = {
        "objective": objective(anchor[fit], target, first, sizes),
        "num_leaves": 15,
        "min_data_in_leaf": 256,
        "learning_rate": .035,
        "lambda_l2": 6,
        "max_bin": 63,
        "num_threads": 3,
        "seed": SEED,
        "deterministic": True,
        "force_col_wise": True,
        "metric": "None",
        "verbosity": -1,
    }
    ref = score_frame(R02 / "ensemble-validation.parquet", frame.filter(hold)).to_numpy()
    np.testing.assert_array_equal(ref, design_data["exact_r02"][hold])
    a, b = (k[hold] for k in design_data["keys"])
    result = {"r02": per_feed_ndcg(a, labels[hold], ref)[1]}
    variants = {"fixed": slice(0, 3), "true": slice(3, 6), "placebo": slice(6, 9)}
    for name, columns in variants.items():
        mat = np.column_stack((x, combined[:, columns], supported)).astype(np.float32)
        train = lgb.Dataset(mat[fit], np.zeros(fit.sum(), np.float32))
        model = lgb.train(params, train, num_boost_round=48)
        rank = ordinal(a, b, anchor[hold] + model.predict(mat[hold], num_threads=3))
        result[name] = per_feed_ndcg(a, labels[hold], rank)[1]
        print("trained", name, flush=True)
    out = {"fit_feeds": int(fit_feed.sum()), "slices": {}}
    early = times[~old] <= TUNE_END
    for wave, mask in (("early", early), ("late", ~early)):
        short = mask & (n[~old] <= 50)
        rows = np.repeat(mask, n[~old])
        comparisons = {}
        for name, values in result.items():
            if name == "true":
                continue
            gap = result["true"] - values
            comparisons[name] = {
                **paired_statistics(gap[mask], user[~old][mask]),
                "short_delta": float(gap[short].mean()),
                "order_oracle": float(np.maximum(gap, 0)[mask].mean()),
            }
        out["slices"][wave] = {
            "feeds": int(mask.sum()),
            "rows": int(rows.sum()),
            "matched_rows": int(supported[hold][rows].sum()),
            "ndcg": {name: float(values[mask].mean()) for name, values in result.items()},
            "comparisons": comparisons,
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--members", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frame, nn = load_frame()
    design_data = design(frame, nn)
    r = read_r(frame)
    users = r["user_id"].filter(r["user_id"] > 0).unique()
    mu, sd, model, p = production(args.manifest, args.members, users, r["timestamp"].min())
    print(json.dumps(p), flush=True)
    features, report = r_features(r, (mu, sd, model))
    if not features.select(KEYS).equals(frame.select(KEYS)):
        raise ValueError("Misaligned R clock features")
    out = {"production": p, "coverage": report, "ranking": ranking(frame, design_data, features)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
