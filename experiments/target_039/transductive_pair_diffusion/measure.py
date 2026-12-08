"""Compare labeled-only and covariate-only diffusion of directed first-slot comparisons."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.target_039.new_signal.positive_regimes import (
    FIT_END,
    OOF,
    PREPARED,
    R02,
    SEEDS,
    TUNE_END,
    ordinal,
    paired_bootstrap,
    per_feed_ndcg,
)

CACHE = Path("/tmp/avito-observation-neural-039")
SID = ROOT / "solution/sid-next-item-20261118/per_feed.parquet"
KEYS = ("feed_id", "item_id")
PREFIX = 8
K = 24
DIM = 32
ITERATIONS = 8
TARGET_MIX = 0.5
SEED = 20261119


def read_scores(path, expected):
    scores = pl.read_parquet(path, columns=[*KEYS, "score"]).sort(KEYS)
    if not scores.select(KEYS).equals(expected.select(KEYS)):
        raise ValueError(f"Candidate key mismatch in {path}")
    if not scores["score"].is_finite().all():
        raise ValueError(f"Non-finite score in {path}")
    return scores["score"].to_numpy()


def covariates():
    features = (
        pl.scan_parquet(CACHE / "validation.parquet")
        .select(*KEYS, "timestamp", "user_id")
        .with_row_index("latent_row")
        .collect()
        .sort(KEYS)
    )
    taxonomy = pl.scan_parquet(sorted((PREPARED / "val").glob("*.parquet"))).select(
        *KEYS, "category_id"
    ).collect().sort(KEYS)
    if not taxonomy.select(KEYS).equals(features.select(KEYS)):
        raise ValueError("Covariate cache does not match official candidate keys")
    features = features.with_columns(taxonomy["category_id"])
    feed, item = (features[k].to_numpy() for k in KEYS)
    ids, group_starts, sizes = np.unique(feed, return_index=True, return_counts=True)
    group = np.repeat(np.arange(len(ids)), sizes)
    times = features["timestamp"].to_numpy()[group_starts]
    user = features["user_id"].to_numpy()[group_starts]
    user = np.where(user > 0, user, -ids.astype(np.int64) - 1)
    early = (times > FIT_END) & (times <= TUNE_END)
    late = times > TUNE_END
    fit = times <= FIT_END
    protected = np.unique(user[~fit & (user > 0)])
    sources = fit & (~np.isin(user, protected))
    if [int(x.sum()) for x in (fit, sources, early, late)] != [7543, 7533, 2069, 4811]:
        raise ValueError("Official temporal split or donor user isolation failed")
    old = fit[group]
    early_keys, held_keys = features.filter(old), features.filter(~old)
    ranks = []
    for seed in SEEDS:
        score = np.empty(len(features), dtype=np.float32)
        score[old] = read_scores(OOF / f"oof_nn_seed-{seed}.parquet", early_keys)
        score[~old] = read_scores(R02 / f"seed-{seed}/validation_predictions.parquet", held_keys)
        ranks.append(ordinal(feed, item, score))
    base = ordinal(feed, item, np.mean(ranks, axis=0, dtype=np.float64))
    reference = read_scores(R02 / "ensemble-validation.parquet", held_keys)
    np.testing.assert_array_equal(reference, base[~old])
    first = np.flatnonzero(base == sizes[group])
    if len(first) != len(ids) or not np.array_equal(feed[first], ids):
        raise ValueError("Every feed must have one r02 leader")
    raw_rank = sizes[group] + 1 - base.astype(np.int64)
    candidate = np.flatnonzero((raw_rank > 1) & (raw_rank <= PREFIX) & (item > 0))
    leader = first[group[candidate]]
    keep = item[leader] > 0
    candidate, leader = candidate[keep], leader[keep]
    g = group[candidate]
    cat = features["category_id"].to_numpy()
    bucket = (
        100 * np.digitize(raw_rank[candidate], [3, 4, 6])
        + 10 * np.digitize(sizes[g], [51, 120])
        + (cat[candidate] == cat[leader])
    )
    hidden = np.load(CACHE / "validation.npy", allow_pickle=False, mmap_mode="r")
    row = features["latent_row"].to_numpy()
    a, b = hidden[row[leader]], hidden[row[candidate]]
    raw = np.column_stack((b - a, 0.35 * (a + b))).astype(np.float32)
    fit_nodes = sources[g]
    center = raw[fit_nodes].mean(0, dtype=np.float64).astype(np.float32)
    centered = raw - center
    fitting = centered[fit_nodes]
    eig, basis = np.linalg.eigh((fitting.T @ fitting).astype(np.float64) / len(fitting))
    projection = basis[:, -DIM:] / np.sqrt(eig[-DIM:] + 0.1 * eig[-DIM:].mean())
    matrix = centered @ projection.astype(np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True).clip(min=1e-7)
    return (
        features, ids, times, user, sizes, group, fit_nodes, base,
        candidate, leader, g, raw_rank, bucket, matrix,
    )


def labels_for(fitting_features, fit_mask):
    """Read exactly one temporal slice, with a separate feature-only graph builder."""
    predicate = pl.col("timestamp") <= FIT_END if fit_mask else pl.col("timestamp") > FIT_END
    target = (
        pl.scan_parquet(CACHE / "validation.parquet").filter(predicate)
        .select(*KEYS, "target").sort(KEYS).collect()
    )
    if not target.select(KEYS).equals(fitting_features.select(KEYS)):
        raise ValueError("Target slice does not align with known keys")
    if not target["target"].is_in([0, 1]).all():
        raise ValueError("Expected binary outcomes")
    return target["target"].to_numpy().astype(np.float32)


def graph(q, b, users_q, users_b):
    n = len(q)
    out = np.empty((n, K), dtype=np.int32)
    weight = np.empty((n, K), dtype=np.float32)
    size = len(b)
    for start in range(0, n, 256):
        stop = min(start + 256, n)
        best = q[start:stop] @ b.T
        valid = users_q[start:stop, None] != users_b[None, :]
        best[~valid] = -np.inf
        count = min(K, size)
        shortlist = np.argpartition(best, size - count, axis=1)[:, -count:]
        sorted_order = np.lexsort((shortlist, -np.take_along_axis(best, shortlist, axis=1)), axis=1)
        indices = np.take_along_axis(shortlist, sorted_order, axis=1)
        scores = np.take_along_axis(best, indices, axis=1)
        if not np.isfinite(scores[:, 0]).all():
            raise ValueError("No eligible donor from a different user")
        w = np.exp((scores - scores[:, :1]) / 0.12)
        out[start:stop, :count] = indices
        weight[start:stop, :count] = w / w.sum(1, keepdims=True)
        out[start:stop, count:] = 0
        weight[start:stop, count:] = 0
    return out, weight


def unrelated_users(users, rng):
    indexes = []
    for u in users:
        pool = np.flatnonzero(users != u)
        draw = rng.choice(pool, size=K, replace=len(pool) < K)
        indexes.append(draw)
    return np.asarray(indexes, dtype=np.int32)


def diffuse(inductive, neighbors, weight):
    score = inductive.copy()
    for _ in range(ITERATIONS):
        score = (1 - TARGET_MIX) * inductive + TARGET_MIX * (score[neighbors] * weight).sum(axis=1)
    return score


def prediction_hash(scores):
    values = np.ascontiguousarray(np.stack(list(scores.values())))
    return hashlib.sha256(values.tobytes()).hexdigest()


def predict(data):
    (features, ids, times, user, sizes, group, fit_nodes, base,
     candidate, leader, g, rank, bucket, matrix) = data
    row_fit = times[group] <= FIT_END
    y = np.full(len(features), np.nan, dtype=np.float32)
    y[row_fit] = labels_for(features.filter(row_fit), True)
    label = y[candidate] - y[leader]
    if not np.isfinite(label[fit_nodes]).all() or np.isfinite(label[times[g] > FIT_END]).any():
        raise ValueError("Held labels must be unavailable during the covariate graph stage")
    rng = np.random.default_rng(SEED)
    output = {}
    for name, wave in (
        ("early", (times > FIT_END) & (times <= TUNE_END)),
        ("late", times > TUNE_END),
    ):
        target = wave[g]
        scores = {
            k: np.full(len(g), np.nan, dtype=np.float64)
            for k in ("stratum", "inductive", "transductive", "rewired", "matched_rewired")
        }
        for key in np.unique(bucket[target]):
            query = np.flatnonzero(target & (bucket == key))
            known = np.flatnonzero(fit_nodes & (bucket == key))
            if len(known) < K or len(np.unique(user[g[query]])) < 2:
                continue
            knn, w = graph(matrix[query], matrix[known], user[g[query]], user[g[known]])
            prior = float(label[known].mean())
            inductive = 0.85 * (label[known][knn] * w).sum(axis=1) + 0.15 * prior
            u_knn, u_w = graph(matrix[query], matrix[query], user[g[query]], user[g[query]])
            placebo = unrelated_users(user[g[query]], rng)
            scores["stratum"][query] = prior
            scores["inductive"][query] = inductive
            actual = diffuse(inductive, u_knn, u_w)
            rewired = diffuse(inductive, placebo, u_w)
            matched = np.empty_like(rewired)
            matched[np.argsort(rewired, kind="stable")] = np.sort(actual)
            scores["transductive"][query] = actual
            scores["rewired"][query] = rewired
            scores["matched_rewired"][query] = matched
        for prediction in scores.values():
            prediction.setflags(write=False)
        output[name] = wave, scores, prediction_hash(scores)
    return output


def evaluate(data, model):
    if any(prediction_hash(scores) != digest for _, scores, digest in model.values()):
        raise ValueError("A prediction changed after the feature-only graph stage")
    (features, ids, times, user, sizes, group, fit_nodes, base,
     candidate, leader, g, rank, bucket, matrix) = data
    cut = times > FIT_END
    held = cut[group]
    y = np.zeros(len(features), dtype=np.float32)
    y[held] = labels_for(features.filter(held), False)
    archived = pl.read_parquet(
        R02 / "ensemble-validation.parquet", columns=[*KEYS, "target"]
    ).sort(KEYS)
    if not archived.select(KEYS).equals(features.filter(held).select(KEYS)):
        raise ValueError("Official and archived held keys differ")
    np.testing.assert_array_equal(archived["target"].to_numpy(), y[held])
    original = per_feed_ndcg(features["feed_id"].to_numpy()[held], y[held], base[held])[1]
    sid = pl.read_parquet(SID).sort("feed_id")
    np.testing.assert_array_equal(sid["feed_id"].to_numpy(), ids[cut])
    np.testing.assert_allclose(sid["r02"].to_numpy(), original, atol=1e-12, rtol=0)
    gate = (sizes[cut] >= 51) & (sizes[cut] <= 119)
    incumbent = np.where(gate, sid["deployment_behavioral"].to_numpy(), original)
    feed = features["feed_id"].to_numpy()
    diff = y[candidate] - y[leader]
    discount = 1 - 1 / np.log2(rank[candidate] + 1)
    split = {}
    for name, (wave, scores, state) in model.items():
        people = user[wave]
        seen = np.isfinite(scores["inductive"])
        values = {"r02": original[wave[cut]], "sid": incumbent[wave[cut]]}
        counts = {}
        metrics = {}
        for arm, pred in scores.items():
            if not np.array_equal(seen, np.isfinite(pred)):
                raise ValueError("Graph variants do not have matched support")
            use = seen & wave[g]
            eligible = np.flatnonzero(use)
            gain = pred * discount
            order = eligible[np.lexsort((rank[candidate[eligible]], -gain[eligible], g[eligible]))]
            best = order[np.r_[True, np.diff(g[order]) != 0]]
            best = best[gain[best] > 0]
            lead, substitute = leader[best], candidate[best]
            new_rank = base.copy()
            new_rank[lead], new_rank[substitute] = base[substitute], base[lead]
            live = per_feed_ndcg(feed[held], y[held], new_rank[held])[1]
            values[arm] = live[wave[cut]]
            values[f"sid_{arm}"] = np.where(gate, incumbent, live)[wave[cut]]
            counts[arm] = len(best)
            discordant = use & (diff != 0)
            metrics[arm] = {
                "mse_all_pairs": float(np.mean((pred[use] - diff[use])**2)),
                "discordant_pair_accuracy": float(np.mean(
                    np.where(pred[discordant] == 0, .5, (pred[discordant] > 0) == (diff[discordant] > 0))
                )),
                "score_sd": float(pred[use].std()),
            }
        split[name] = {
            "feeds": int(wave.sum()),
            "modeled_pairs": int(seen.sum()),
            "unequal_label_pairs": int((seen & (diff != 0)).sum()),
            "swapped_feeds": counts,
            "paired_prediction_metrics": metrics,
            "predictions_frozen_sha256": state,
            "ndcg": {k: float(x.mean()) for k,x in values.items()},
            "delta": {
                f"{a}_minus_{b}": paired_bootstrap(values[a] - values[b], people)
                for a,b in (("transductive","inductive"),("transductive","rewired"),
                            ("transductive","matched_rewired"),("transductive","stratum"),
                            ("sid_transductive","sid_matched_rewired"),
                            ("transductive","r02"),("sid_transductive","sid_inductive"),
                            ("sid_transductive","sid"))
            },
        }
    return split


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, help="Destination for the aggregate results JSON")
    args = cli.parse_args()
    settings = covariates()
    learned = predict(settings)
    print({key: state for key, (*_, state) in learned.items()}, flush=True)
    outcomes = evaluate(settings, learned)
    config = {
        "fit_feeds": 7533, "prefix": PREFIX, "neighbors": K, "latent_dimensions": DIM,
        "iterations": ITERATIONS, "target_mix": TARGET_MIX, "threads": 3,
    }
    report = {"config": config, "held": outcomes}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
