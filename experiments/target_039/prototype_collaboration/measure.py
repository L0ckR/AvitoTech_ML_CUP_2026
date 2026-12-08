"""Cross-category collaborative associations via semantic prototype transfer."""

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix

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
    TRAIN,
    VAL,
    item_vectors,
    load_vectors,
    paired_statistics,
)
from experiments.target_039.strong_supervision.measure import objective
from research.semantic_ids_20261118.quantize import fit_book

CUTOFF = 1789257600
SEED = 62192
EPS = 1e-8
K = 64
WINDOW = 64
HISTORY = ["history__item_id", "history__category_id", "history__item_id__embedding_idx"]
CANDIDATE = ["item_id", "category_id", "item_id__embedding_idx"]


def subset(paths, r_users):
    meta = (
        pl.scan_parquet(paths)
        .select("feed_id", "user_id", "timestamp")
        .filter((pl.col("user_id") > 0) & ~pl.col("user_id").is_in(r_users.implode()))
        .sort("timestamp", "feed_id")
        .unique("user_id", keep="first")
        .collect()
    )
    sampled = pl.col("user_id").hash(SEED) % 5
    selected = meta.filter(
        ((pl.col("timestamp") < CUTOFF) & (sampled <= 1))
        | ((pl.col("timestamp") >= CUTOFF) & (sampled == 0))
    )
    ids = selected["feed_id"].implode()
    histories = (
        pl.scan_parquet(paths)
        .select("feed_id", *[pl.col(k).list.head(WINDOW) for k in HISTORY])
        .filter(pl.col("feed_id").is_in(ids))
        .collect()
        .join(selected, on="feed_id", validate="1:1")
        .sort("feed_id")
    )
    if len(histories) != len(selected):
        raise ValueError("Missing production history")
    return histories


def distinct(frame):
    return (
        frame.select("feed_id", *HISTORY)
        .with_columns(pl.int_ranges(0, pl.col(HISTORY[0]).list.len()).alias("age"))
        .explode(*HISTORY, "age")
        .filter((pl.col(HISTORY[0]) > 0) & (pl.col(HISTORY[2]) >= 0))
        .unique(["feed_id", HISTORY[0]], keep="first")
        .sort("feed_id", "age")
    )


def encode(vectors, centers):
    code = (vectors @ centers.T).argmax(axis=1)
    code[~vectors.any(1)] = -1
    return code


def node_labels(rows, vectors, centers, cats):
    indices = rows[HISTORY[2]].to_numpy()
    ids = rows[HISTORY[0]].to_numpy()
    by_cat = np.searchsorted(cats, rows[HISTORY[1]].to_numpy())
    n = np.empty(len(rows), np.int32)
    for lo in range(0, len(rows), 32768):
        hi = min(lo + 32768, len(rows))
        code = encode(item_vectors(indices[lo:hi], ids[lo:hi], vectors), centers)
        n[lo:hi] = np.where(code >= 0, by_cat[lo:hi] * K + code, -1)
    return n


def learn_graph(rows, nodes, categories):
    users, u = np.unique(rows["feed_id"].to_numpy(), return_inverse=True)
    valid = nodes >= 0
    incidence = csr_matrix(
        (np.ones(valid.sum(), np.float32), (u[valid], nodes[valid])),
        shape=(len(users), categories * K),
    )
    # Allocate exactly one vote per user to each observed category.
    i, j = incidence.nonzero()
    size = np.bincount(i * categories + j // K, weights=incidence.data,
                       minlength=len(users) * categories)
    incidence.data /= size[i * categories + j // K]
    joint = (incidence.T @ incidence).toarray()
    mass = np.asarray(incidence.sum(0)).ravel()
    contrast = np.zeros_like(joint)
    for a in range(categories):
        for b in range(a + 1, categories):
            i = slice(a * K, (a + 1) * K)
            j = slice(b * K, (b + 1) * K)
            observed = joint[i, j]
            seen = observed.sum()
            if seen:
                expected = np.outer(observed.sum(1), observed.sum(0)) / seen
                corrected = np.log((observed + 8) / (expected + 8)).clip(-3, 3)
                contrast[i, j] = corrected
                contrast[j, i] = corrected.T
    return contrast, mass, len(users), incidence.nnz


def matched_map(centers, mass, categories):
    vectors = centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), EPS)
    angle = 1 - vectors @ vectors.T
    by_code = np.arange(len(mass))
    for cat in range(categories):
        local = np.flatnonzero(mass[cat * K:(cat + 1) * K] >= 20)
        start = cat * K
        ordered = local[np.argsort(mass[start + local], kind="stable")]
        bins = max(1, min(4, len(ordered) // 5))
        for block in np.array_split(ordered, bins):
            if len(block) < 2:
                continue
            log_mass = np.log(mass[start + block])
            cost = angle[np.ix_(block, block)] + .25 * np.abs(log_mass[:, None] - log_mass[None, :])
            np.fill_diagonal(cost, 1e6)
            row, col = linear_sum_assignment(cost)
            by_code[start + block[row]] = start + block[col]
    moved = by_code != np.arange(len(mass))
    codec = by_code[moved] % K
    original = np.flatnonzero(moved) % K
    return by_code, {
        "shifted_supported_codes": int(moved.sum()),
        "supported_codes": int((mass >= 20).sum()),
        "average_shifted_center_cosine": float((1 - angle[original, codec]).mean()),
        "median_shifted_abs_log_mass": float(np.median(np.abs(np.log(mass[moved] / mass[by_code[moved]])))),
    }


def witness(rows, nodes, contrast, mass, centers):
    good = (nodes >= 0) & (mass[nodes.clip(0)] >= 20)
    nodes = nodes[good]
    group = rows["feed_id"].to_numpy()[good]
    age = rows["age"].to_numpy()[good]
    _, starts = np.unique(group, return_index=True)
    ends = np.r_[starts[1:], len(group)]
    records = []
    for start, end in zip(starts, ends):
        if age[start] >= 8:
            continue
        a = nodes[start]
        choices = nodes[start:end][(age[start:end] >= 12) & (nodes[start:end] // K != a // K)]
        if len(choices):
            records.append((a, choices[0]))
    a, b = np.asarray(records).T
    rng = np.random.default_rng(SEED)
    band = np.floor(np.log2(mass[a])).astype(np.int32)
    keys = np.stack((a // K, b // K, band), axis=1)
    _, strata = np.unique(keys, axis=0, return_inverse=True)
    control = b.copy()
    for group in range(strata.max() + 1):
        positions = rng.permutation(np.flatnonzero(strata == group))
        control[positions] = b[np.roll(positions, 1)]
    graph = contrast[a, b] - contrast[a, control]
    normalized = centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), EPS)
    cosine = (normalized[a % K] * (normalized[b % K] - normalized[control % K])).sum(1)
    return {
        "matched_pairs": len(graph),
        "pairs_changing_code": int((b != control).sum()),
        "graph_paired_win": float(np.mean((graph > 0) + .5 * (graph == 0))),
        "center_cosine_paired_win": float(np.mean((cosine > 0) + .5 * (cosine == 0))),
        "mean_graph_contrast": float(graph.mean()),
    }


def fit_production(paths, r):
    manifest_users = r["user_id"].filter(r["user_id"] > 0).unique()
    data = subset(paths, manifest_users)
    if data["timestamp"].max() >= r["timestamp"].min():
        raise ValueError("Production history overlaps randomized time")
    fit = distinct(data.filter(pl.col("timestamp") < CUTOFF))
    hold = distinct(data.filter(pl.col("timestamp") >= CUTOFF))
    vectors = load_vectors(TRAIN)
    rng = np.random.default_rng(SEED)
    all_idx = np.unique(fit[HISTORY[2]].to_numpy())
    index = np.sort(rng.choice(all_idx, min(32768, len(all_idx)), replace=False))
    source = item_vectors(index, np.ones(len(index), np.int32), vectors)
    centers = fit_book(source[source.any(1)], rng)
    # Encode directions, independent of small differences in k-means center norm.
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), EPS)
    cats = np.unique(fit[HISTORY[1]].to_numpy())
    fit_nodes = node_labels(fit, vectors, centers, cats)
    hcat = hold[HISTORY[1]].to_numpy()
    hold = hold.filter(pl.Series(np.isin(hcat, cats)))
    hold_nodes = node_labels(hold, vectors, centers, cats)
    contrast, mass, users, edges = learn_graph(fit, fit_nodes, len(cats))
    perm, matched = matched_map(centers, mass, len(cats))
    out = {
        "production_shards": len(paths), "fit_users": users, "fit_user_node_edges": edges,
        "hold_users": int(hold["feed_id"].n_unique()), "semantic_centers": len(centers),
        "category_count": len(cats), **matched,
        "within_production_witness": witness(hold, hold_nodes, contrast, mass, centers),
    }
    observed_id = np.unique(fit[HISTORY[0]].to_numpy())
    return (centers, cats, contrast, mass, perm, observed_id), out


def labels(category, vectors, centers, cats):
    c = np.searchsorted(cats, category)
    p = encode(vectors, centers)
    keep = (cats[c.clip(0, len(cats) - 1)] == category) & (p >= 0)
    return np.where(keep, c * K + p, -1)


def randomized(r, graph):
    centers, cats, contrast, mass, perm, observed_id = graph
    vectors = load_vectors(VAL)
    rows = int(r["item_id"].list.len().sum())
    features = np.zeros((rows, 8), np.float32)
    active = np.zeros(rows, bool)
    moved = np.zeros(rows, bool)
    start = 0
    for record in r.select(*CANDIDATE, *HISTORY).iter_rows():
        item, cat, ix, past, pcat, pix = (np.asarray(a) for a in record)
        end = start + len(item)
        past = past[:WINDOW]
        valid = np.flatnonzero(past > 0)
        _, unique = np.unique(past[valid], return_index=True)
        take = valid[np.sort(unique)]
        if not len(take):
            start = end
            continue
        cand_vec = item_vectors(ix, item, vectors)
        hist_vec = item_vectors(pix[take], past[take], vectors)
        c = labels(cat, cand_vec, centers, cats)
        h = labels(pcat[take], hist_vec, centers, cats)
        keep = (h >= 0) & (mass[h.clip(0)] >= 20)
        supported_candidate = (c >= 0) & (mass[c.clip(0)] >= 20)
        if keep.any():
            h = h[keep]
            hist_vec = hist_vec[keep]
            eligible = (c[:, None] // K != h[None, :] // K) & supported_candidate[:, None]
            distinct_other = np.stack([np.any(eligible[:, h // K == k], axis=1)
                                       for k in np.unique(h // K)], axis=1).sum(1)
            supported = distinct_other >= 1
            active[start:end] = supported
            moved[start:end] = supported & (perm[c.clip(0)] != c)
            # Use one total vote per eligible history category.
            cat_frequency = np.bincount(h // K)[h // K]
            weights = eligible / cat_frequency
            maxdenom = weights.sum(1).clip(1)
            cosine = cand_vec @ hist_vec.T
            real = contrast[c.clip(0)[:, None], h[None, :]]
            fake = contrast[perm[c.clip(0)][:, None], h[None, :]]
            for i, cos in enumerate((cosine, real, fake)):
                average = (weights * cos).sum(1) / maxdenom
                maximum = np.max(np.where(eligible, cos, -3), axis=1)
                features[start:end, 2 * i] = average
                features[start:end, 2 * i + 1] = np.where(supported, maximum, 0)
            features[start:end, 6] = np.where(c >= 0, np.log1p(mass[c.clip(0)]), 0)
            features[start:end, 7] = distinct_other
        start = end
    key = r.select(*KEYS).explode("item_id")
    fields = [pl.Series(f"f{i}", features[:, i]) for i in range(features.shape[1])]
    observed = np.isin(key["item_id"].to_numpy(), observed_id)
    return key.with_columns(
        *fields, pl.Series("active", active), pl.Series("moved", moved),
        pl.Series("id_seen_in_p_fit", observed),
    ).sort(KEYS)


def ranking(frame, d, vector):
    ts = d["times"]
    user = d["users"]
    old = ts <= FIT_END
    fit_feed = old & ~np.isin(user, user[~old & (user > 0)])
    fit = fit_feed[d["row_group"]]
    hold = (~old)[d["row_group"]]
    n = d["groups"]
    labels = d["candidate_labels"]
    sizes = n[fit_feed]
    first = np.r_[0, sizes.cumsum()[:-1]]
    target = labels[fit] / np.repeat(np.add.reduceat(labels[fit], first), sizes)
    x = d["matrix"]
    anchor = d["anchor"]
    common = vector.select("f0", "f1", "f6", "f7").to_numpy()
    params = {"objective": objective(anchor[fit], target, first, sizes), "num_leaves": 15,
              "min_data_in_leaf": 256, "learning_rate": .035, "lambda_l2": 6, "max_bin": 63,
              "num_threads": 3, "seed": SEED, "deterministic": True, "force_col_wise": True,
              "metric": "None", "verbosity": -1}
    ref = score_frame(R02 / "ensemble-validation.parquet", frame.filter(hold)).to_numpy()
    np.testing.assert_array_equal(ref, d["exact_r02"][hold])
    a, b = (k[hold] for k in d["keys"])
    result = {"r02": per_feed_ndcg(a, labels[hold], ref)[1]}
    support = vector["active"].to_numpy()
    moved = vector["moved"].to_numpy()
    exact = vector["id_seen_in_p_fit"].to_numpy()[hold]
    for name, columns in (("cosine", []), ("graph", ["f2", "f3"]), ("placebo", ["f4", "f5"])):
        extra = vector.select(columns).to_numpy() if columns else np.zeros((len(vector), 0))
        matrix = np.column_stack((x, common, support, extra)).astype(np.float32)
        model = lgb.train(params, lgb.Dataset(matrix[fit], np.zeros(fit.sum(), np.float32)), num_boost_round=48)
        rank = ordinal(a, b, anchor[hold] + model.predict(matrix[hold], num_threads=3))
        result[name] = per_feed_ndcg(a, labels[hold], rank)[1]
        print("rank fit", name, flush=True)
    out = {"fit_feeds": int(fit_feed.sum()), "slices": {}}
    early = ts[~old] <= TUNE_END
    for wave, mask in (("early", early), ("late", ~early)):
        rows = np.repeat(mask, n[~old])
        out["slices"][wave] = {
            "candidate_coverage": float(support[hold][rows].mean()),
            "exact_id_coverage_in_sample": float(exact[rows].mean()),
            "prototype_coverage_without_exact_id": float(support[hold][rows & ~exact].mean()),
            "positive_coverage": float(support[hold][rows & (labels[hold] == 1)].mean()),
            "placebo_shifted_coverage": float(moved[hold][rows].mean()),
            "ndcg": {name: float(v[mask].mean()) for name, v in result.items()},
            "paired": {name: {**paired_statistics((result["graph"] - v)[mask], user[~old][mask]),
                              "hindsight_best_tested_order": float(np.maximum(0, result["graph"] - v)[mask].mean())}
                       for name, v in result.items() if name != "graph"},
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = [x["path"] for x in json.loads(args.manifest.read_text()).values()]
    if len(paths) != 62 or len(set(paths)) != 62:
        raise ValueError("Expected 62 unique checked production shard paths")
    r = (pl.scan_parquet(sorted((VAL / "impressions").glob("*.parquet")))
         .select("feed_id", "user_id", "timestamp", "target", *HISTORY, *CANDIDATE)
         .sort("feed_id").collect())
    graph, production = fit_production(paths, r)
    print(json.dumps(production, indent=2), flush=True)
    frame, nn = load_frame()
    actual = r.select(*KEYS, "target").explode("item_id", "target").sort(KEYS)
    if not frame.select(*KEYS, "target").equals(actual):
        raise ValueError("Expected randomized validation labels in frozen frame")
    features = randomized(r, graph)
    if not features.select(KEYS).equals(frame.select(KEYS)):
        raise ValueError("Misaligned candidate graph features")
    results = {"production": production, "ranking": ranking(frame, design(frame, nn), features)}
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
