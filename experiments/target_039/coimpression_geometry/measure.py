"""Measure ranking transfer from exact-item co-impressions in production."""

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.sparse import coo_matrix

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.target_039.new_signal.positive_regimes import (
    FIT_END,
    PREPARED,
    R02,
    TUNE_END,
    design,
    load_frame,
    ordinal,
    paired_bootstrap,
    per_feed_ndcg,
    score_frame,
)
from experiments.target_039.strong_supervision.measure import objective

KEYS = ("feed_id", "item_id")
ITEM = ("item_id", "category_id")
SEED = 20261119
DIMENSIONS = 24
MIN_DEGREE = 3
THREADS = 4


def unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True).clip(min=1e-8)


def graph():
    paths = sorted((PREPARED / "train").glob("*.parquet"))
    if len(paths) != 64:
        raise ValueError("Expected 64 prepared production feature shards")
    held = [path for index, path in enumerate(paths) if index % 16 == 7]
    train = [path for index, path in enumerate(paths) if index % 16 != 7]
    latest_train = (
        pl.scan_parquet(train).select(pl.col("timestamp").max()).collect().item()
    )
    source = (
        pl.scan_parquet(train)
        .select("feed_id", *ITEM)
        .filter((pl.col("item_id") > 0) & (pl.col("category_id") > 0))
    )
    nodes = (
        source.group_by(ITEM)
        .agg(pl.len().alias("degree"))
        .filter(pl.col("degree") >= MIN_DEGREE)
        .sort(ITEM)
        .collect()
        .with_row_index("item_index")
    )
    edges = (
        source.join(nodes.lazy(), on=ITEM, how="inner", validate="m:1")
        .select("feed_id", "item_index")
        .collect()
    )
    _, feeds = np.unique(edges["feed_id"].to_numpy(), return_inverse=True)
    items = edges["item_index"].to_numpy().astype(np.int32)
    rows = int(feeds.max()) + 1
    feed_degree = np.bincount(feeds, minlength=rows).astype(np.float32)
    item_degree = nodes["degree"].to_numpy()
    weight = 1.0 / np.sqrt(feed_degree[feeds] * item_degree.astype(np.float32)[items])
    incidence = coo_matrix(
        (weight, (feeds, items)), shape=(rows, len(nodes)), dtype=np.float32
    ).tocsr()
    del edges, feeds, items, weight

    rng = np.random.default_rng(SEED)
    sketch = rng.standard_normal((rows, DIMENSIONS + 9), dtype=np.float32)
    basis, _ = np.linalg.qr(sketch, mode="reduced")
    for _ in range(2):
        basis, _ = np.linalg.qr(incidence @ (incidence.T @ basis), mode="reduced")
    loadings = incidence.T @ basis
    _, directions = np.linalg.eigh(loadings.T @ loadings)
    # Drop the leading degree-normalized direction.
    vectors = loadings @ directions[:, -DIMENSIONS - 1 : -1]
    category = nodes["category_id"].to_numpy()
    for value in np.unique(category):
        same_category = category == value
        vectors[same_category] -= vectors[same_category].mean(axis=0)
    vectors = unit(vectors).astype(np.float32)

    degree_bin = np.digitize(item_degree, [5, 9, 17, 33, 65, 129])
    _, strata = np.unique(
        np.column_stack((category, degree_bin)), axis=0, return_inverse=True
    )
    by_stratum = np.argsort(strata, kind="stable")
    boundaries = np.flatnonzero(np.diff(strata[by_stratum])) + 1
    permutation = np.arange(len(nodes))
    for stratum in np.split(by_stratum, boundaries):
        rotated = rng.permutation(stratum)
        permutation[rotated] = np.roll(rotated, 1)
    report = {
        "shards": len(train),
        "feeds": rows,
        "items": len(nodes),
        "edges": incidence.nnz,
        "rotated_node_fraction": float(np.mean(permutation != np.arange(len(nodes)))),
    }
    print("Production graph", report, flush=True)
    return nodes, vectors, permutation, held, latest_train, report


def context_features(frame, nodes, vectors, permutation):
    candidates = frame.select(*KEYS, "category_id").join(
        nodes, on=ITEM, how="left", validate="m:1", maintain_order="left"
    )
    if not frame.select(KEYS).equals(candidates.select(KEYS)):
        raise ValueError("Candidate graph keys changed")
    indices = candidates["item_index"].fill_null(-1).cast(pl.Int64).to_numpy()
    degree = candidates["degree"].fill_null(0).to_numpy()
    category = candidates["category_id"].to_numpy()
    feeds = candidates["feed_id"].to_numpy()
    boundaries = np.r_[0, np.flatnonzero(np.diff(feeds)) + 1, len(feeds)]
    known = indices >= 0
    covered = np.zeros(len(feeds), dtype=bool)
    support = np.column_stack((known, np.log1p(degree), np.zeros(len(feeds)))).astype(
        np.float32
    )
    true = np.full((len(feeds), 2), np.nan, dtype=np.float32)
    shuffled = true.copy()
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        rows = np.flatnonzero(known[start:end]) + start
        if len(rows) < 3:
            continue
        groups = category[rows]
        foreign = groups[:, None] != groups[None, :]
        count = foreign.sum(axis=1)
        eligible = count >= 2
        if not eligible.any():
            continue
        covered[rows[eligible]] = True
        support[rows, 2] = np.log1p(count)
        item_indices = indices[rows]
        for output, ids in ((true, item_indices), (shuffled, permutation[item_indices])):
            embeddings = vectors[ids]
            context = unit(foreign @ embeddings)
            mean_similarity = np.sum(context * embeddings, axis=1)
            max_similarity = np.where(foreign, embeddings @ embeddings.T, -2.0).max(
                axis=1
            )
            output[rows[eligible], 0] = mean_similarity[eligible]
            output[rows[eligible], 1] = max_similarity[eligible]
    return support, true, shuffled, covered


def covered_slot_oracle(reference, items, feeds, labels, covered):
    rows = np.flatnonzero(covered)
    original = rows[np.lexsort((-reference[rows], feeds[rows]))]
    oracle = rows[
        np.lexsort((items[rows], -reference[rows], -labels[rows], feeds[rows]))
    ]
    score = reference.copy()
    score[oracle] = reference[original]
    return per_feed_ndcg(feeds, labels, score)[1]


def held_production(paths, nodes, vectors, permutation):
    frame = (
        pl.scan_parquet(paths)
        .select(*KEYS, "category_id")
        .filter((pl.col("feed_id").cast(pl.Int64) % 9) == 0)
        .sort(KEYS)
        .collect()
    )
    _, true, shuffled, covered = context_features(frame, nodes, vectors, permutation)
    actual, control = true[covered], shuffled[covered]
    return {
        "feeds": frame["feed_id"].n_unique(),
        "covered_rows": int(covered.sum()),
        "true_mean": actual.mean(axis=0, dtype=np.float64).tolist(),
        "permuted_mean": control.mean(axis=0, dtype=np.float64).tolist(),
        "strict_higher_mean_context_fraction": float(np.mean(actual[:, 0] > control[:, 0])),
    }


def fit_rankers(frame, nn, support, true, shuffled, covered):
    data = design(frame, nn)
    fit_feeds = data["times"] <= FIT_END
    fit_rows = fit_feeds[data["row_group"]]
    fit_sizes = data["groups"][fit_feeds]
    starts = np.r_[0, fit_sizes.cumsum()[:-1]]
    labels = data["candidate_labels"]
    target = labels[fit_rows]
    target = target / np.repeat(np.add.reduceat(target, starts), fit_sizes)
    anchor = data["anchor"]

    validation = ~fit_rows
    reference = score_frame(
        R02 / "ensemble-validation.parquet", frame.filter(validation)
    ).to_numpy()
    np.testing.assert_array_equal(reference, data["exact_r02"][validation])
    feeds, items = (key[validation] for key in data["keys"])
    truth = frame["target"].to_numpy()[validation]
    covered = covered[validation]
    scores = {
        "r02": per_feed_ndcg(feeds, labels[validation], reference)[1],
        "oracle": covered_slot_oracle(reference, items, feeds, truth, covered),
    }
    params = {
        "objective": objective(anchor[fit_rows], target, starts, fit_sizes),
        "num_leaves": 15,
        "min_data_in_leaf": 256,
        "learning_rate": 0.035,
        "lambda_l2": 6.0,
        "max_bin": 63,
        "metric": "None",
        "num_threads": THREADS,
        "seed": SEED,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    }
    common = np.column_stack((data["matrix"], support)).astype(np.float32)
    for name, features in (
        ("coverage", common),
        ("true", np.column_stack((common, true))),
        ("shuffled", np.column_stack((common, shuffled))),
    ):
        dataset = lgb.Dataset(
            features[fit_rows], np.zeros(int(fit_rows.sum()), dtype=np.float32)
        )
        model = lgb.train(params, dataset, num_boost_round=64)
        residual = model.predict(features[validation], num_threads=THREADS)
        ranking = ordinal(feeds, items, anchor[validation] + residual)
        scores[name] = per_feed_ndcg(feeds, labels[validation], ranking)[1]
        print("Finished OOF ranker", name, flush=True)

    held_times = data["times"][~fit_feeds]
    held_users = data["users"][~fit_feeds]
    held_sizes = data["groups"][~fit_feeds]
    output = {}
    waves = (("early", held_times <= TUNE_END), ("late", held_times > TUNE_END))
    for wave, groups in waves:
        rows = np.repeat(groups, held_sizes)
        output[wave] = {
            "feeds": int(groups.sum()),
            "covered_candidates": float(covered[rows].mean()),
            "covered_positives": float(covered[rows & (truth == 1)].mean()),
            "ndcg": {name: float(ndcg[groups].mean()) for name, ndcg in scores.items()},
            "delta": {
                f"true_minus_{name}": paired_bootstrap(
                    (scores["true"] - scores[name])[groups], held_users[groups]
                )
                for name in ("r02", "coverage", "shuffled")
            },
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination for the results JSON")
    args = parser.parse_args()
    nodes, vectors, permutation, held, latest_train, graph_report = graph()
    geometry = held_production(held, nodes, vectors, permutation)
    frame, nn = load_frame()
    if latest_train >= frame["timestamp"].min():
        raise ValueError("The production graph overlaps the randomized waves in time")
    features = context_features(frame, nodes, vectors, permutation)
    print("Held production geometry", geometry, flush=True)
    result = {
        "graph": graph_report,
        "production_held_geometry": geometry,
        "randomized": fit_rankers(frame, nn, *features),
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
