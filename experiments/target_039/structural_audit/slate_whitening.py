from pathlib import Path
import json

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import ndtri

from experiments.target_039.retrieval.measure import (
    FIT_END, KEYS, R02, TUNE_END, VAL, item_vectors, load_scores, load_vectors,
    ordinal, per_feed_ndcg, unit,
)
from experiments.neural_fulltrain_20261117.compare import paired_bootstrap

SLATE_COLUMNS = ("item_id", "category_id", "item_id__embedding_idx", "target")
HISTORY = ("history__item_id", "history__item_id__embedding_idx")
N_FEATURES = 3


def compute_features(slates, vectors):
    parts = []
    for row in slates.iter_rows(named=True):
        cats = np.asarray(row["category_id"])
        items = item_vectors(row["item_id__embedding_idx"], row["item_id"], vectors)
        valid = np.any(items, axis=1)
        known = np.array(row[HISTORY[0]]) > 0
        embed = np.array(row[HISTORY[1]], dtype=np.int32)
        valid_history = np.flatnonzero(known & (embed >= 0))
        history_ids = np.asarray(row[HISTORY[0]])[valid_history]
        _, first = np.unique(history_ids, return_index=True)
        offsets = valid_history[np.sort(first)]
        history = item_vectors(embed[offsets], np.asarray(row[HISTORY[0]], dtype=np.int32)[offsets], vectors)
        queries = [
            unit(np.float32(row["user_embedding"])),
            unit(history[offsets < 32].sum(axis=0)),
            unit(history.sum(axis=0)),
        ]
        ordinary = np.zeros((len(cats), N_FEATURES), dtype=np.float32)
        adjusted = np.zeros_like(ordinary)
        eligible = np.zeros(len(cats), dtype=bool)
        for cat in np.unique(cats):
            indices = np.flatnonzero((cats == cat) & valid)
            n = len(indices)
            if n < 4 or cat <= 0:
                continue
            x = items[indices].astype(np.float64)
            x -= x.mean(axis=0)
            g = x @ x.T
            length = np.trace(g)
            if length <= 1e-6:
                continue
            raw = x @ np.asarray(queries).T
            eigen, basis = np.linalg.eigh(g)
            scale = np.sqrt(np.maximum(eigen, 0) + length / (n-1.0))
            whitened = basis @ ((basis.T @ raw) / scale[:, None])
            # Give both coordinate systems the same local RMS.
            for result, scores in ((ordinary, raw), (adjusted, whitened)):
                result[indices] = (scores / np.sqrt(np.square(scores).mean(axis=0)).clip(min=1e-5)).clip(-5.0, 5.0)
            eligible[indices] = True
        parts.append(pl.DataFrame({
            "feed_id": np.repeat(row["feed_id"], len(cats)).astype(np.int32),
            "item_id": np.asarray(row["item_id"], dtype=np.int32),
            "eligible": eligible,
            **{f"raw{k}": ordinary[:, k] for k in range(N_FEATURES)},
            **{f"local{k}": adjusted[:, k] for k in range(N_FEATURES)},
        }))
    return pl.concat(parts).sort(*KEYS)


def fit(rows, anchor, features, eligible):
    feed, item, category, y = (rows[c].to_numpy() for c in (*KEYS, "category_id", "target"))
    keep = np.flatnonzero(eligible)
    ordered = keep[np.lexsort((item[keep], category[keep], feed[keep]))]
    split = (np.diff(feed[ordered]) != 0) | (np.diff(category[ordered]) != 0)
    starts = np.r_[0, np.flatnonzero(split)+1]
    sizes = np.diff(starts, append=len(ordered))
    positives = np.add.reduceat(y[ordered], starts)
    informative = (positives > 0) & (positives < sizes)
    ordered = ordered[np.repeat(informative, sizes)]
    sizes = sizes[informative]
    positives = positives[informative]
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    groups = np.repeat(np.arange(len(starts)), sizes)
    _, by_feed, counts = np.unique(feed[ordered[starts]], return_inverse=True, return_counts=True)
    weight = 1.0 / (counts[by_feed] * len(counts))
    target = y[ordered] / positives[groups]
    base = anchor[ordered]
    x = features[ordered].astype(np.float64)
    ridge = 0.025

    def objective(beta):
        score = base + x @ beta
        score -= np.maximum.reduceat(score, starts)[groups]
        exp = np.exp(score)
        partition = np.add.reduceat(exp, starts)
        loss = weight @ (np.log(partition) - np.add.reduceat(target*score, starts))
        gradient = x.T @ ((exp / partition[groups] - target) * weight[groups])
        return loss + 0.5*ridge*(beta @ beta), gradient + ridge * beta

    out = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B", options={"ftol": 1e-12, "gtol": 1e-9})
    if not out.success:
        raise ValueError(out.message)
    return out.x, {"fit_groups": len(starts), "fit_feeds": len(counts), "objective": out.fun, "weights": out.x.tolist()}


def evaluate(categories, rows, base, feature, anchor, keep):
    feed, item, y = (rows[c].to_numpy() for c in (*KEYS, "target"))
    candidates = np.flatnonzero(keep)
    fixed = candidates[np.lexsort((-base[candidates], categories[candidates], feed[candidates]))]
    order = candidates[np.lexsort((item[candidates], -feature[candidates], categories[candidates], feed[candidates]))]
    result = base.copy()
    result[order] = base[fixed]
    check_slot = np.lexsort((-base, feed))
    check_new = np.lexsort((-result, feed))
    np.testing.assert_array_equal(feed[check_new], feed[check_slot])
    np.testing.assert_array_equal(categories[check_new], categories[check_slot])
    return per_feed_ndcg(feed, y, result)


def main():
    slates = pl.scan_parquet(VAL / "impressions/*.parquet").select(
        "feed_id", "timestamp", "user_id", *SLATE_COLUMNS, *HISTORY, "user_embedding"
    ).sort("feed_id").collect()
    rows = slates.select("feed_id", "timestamp", *SLATE_COLUMNS).explode(*SLATE_COLUMNS).sort(KEYS)
    if rows.select(pl.struct(KEYS).n_unique()).item() != len(rows):
        raise ValueError("Duplicate pair")
    features = compute_features(slates, load_vectors(VAL))
    if not features.select(KEYS).equals(rows.select(KEYS)):
        raise ValueError("Raw features do not cover official keys")
    print("features ready", features.shape, flush=True)
    train = rows["timestamp"].to_numpy() <= FIT_END
    held = rows.filter(~train)
    feed, item = (rows[c].to_numpy() for c in KEYS)
    score = np.empty((len(rows), 3), dtype=np.float32)
    score[train] = load_scores(rows.filter(train), True)
    score[~train] = load_scores(held, False)
    base = ordinal(feed, item, np.mean([ordinal(feed, item, s) for s in score.T], axis=0))
    archive = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(KEYS)
    np.testing.assert_array_equal(archive["score"], base[~train])
    np.testing.assert_array_equal(archive["target"], held["target"])
    _, _, counts = np.unique(feed, return_index=True, return_counts=True)
    anchor = ndtri((base-0.5) / np.repeat(counts, counts))
    cate = held["category_id"].to_numpy()
    eligible = features["eligible"].to_numpy()
    held_meta = slates.filter(pl.col("timestamp") > FIT_END)
    feed_held, baseline = per_feed_ndcg(held["feed_id"].to_numpy(), held["target"].to_numpy(), base[~train])
    np.testing.assert_array_equal(held_meta["feed_id"], feed_held)
    scores = {"r02": baseline}
    info = {}
    for mode in ("raw", "local"):
        values = features.select([f"{mode}{k}" for k in range(N_FEATURES)]).to_numpy()
        beta, info[mode] = fit(rows.filter(train), anchor[train], values[train], eligible[train])
        corrected = anchor[~train] + values[~train] @ beta
        f, scores[mode] = evaluate(cate, held, base[~train], corrected, anchor[~train], eligible[~train])
        np.testing.assert_array_equal(f, feed_held)
        print(mode, info[mode], flush=True)
    # Oracle is confined to the same eligible category slots. Preserve r02 within a label.
    y = held["target"].to_numpy()
    f, scores["oracle"] = evaluate(cate, held, base[~train], 1.0 * y + (base[~train] / 1000.0), anchor[~train], eligible[~train])
    np.testing.assert_array_equal(f, feed_held)
    users, times = (held_meta[k].to_numpy() for k in ("user_id", "timestamp"))
    clusters = np.where(users > 0, users, -feed_held.astype(np.int64)-1)
    result = {"fit": info, "held": {}}
    for wave, take in (("tune", times <= TUNE_END), ("late", times > TUNE_END)):
        rows_take = held["timestamp"].to_numpy() <= TUNE_END
        if wave == "late":
            rows_take = ~rows_take
        visible = eligible[~train][rows_take]
        result["held"][wave] = {
            "eligible_rows": float(visible.mean()),
            "eligible_positives": float(visible[y[rows_take]>0].mean()),
            "metrics": {k: float(v[take].mean()) for k,v in scores.items()},
            "contrasts": {
                f"{a}_minus_{b}": paired_bootstrap((scores[a]-scores[b])[take], clusters[take])
                for a,b in (("raw","r02"),("local","r02"),("local","raw"))
            },
        }
    path = Path(__file__).with_name("slate_whitening_results.json")
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(path, flush=True)

if __name__ == "__main__":
    main()
