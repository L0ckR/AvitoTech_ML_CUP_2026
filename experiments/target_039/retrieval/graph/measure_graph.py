"""Check latent co-interaction factors, with support-matched shuffled controls."""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from measure import (
    FIT_END,
    KEYS,
    R02,
    TRAIN,
    TUNE_END,
    VAL,
    design,
    fit_logit,
    ordinal,
    paired_statistics,
    per_feed_ndcg,
)

HISTORY_ID = "history__item_id"
HISTORY_CATEGORY = "history__category_id"
TEST = Path("/tmp/avito-ml-cup-2026/neural-raw/test")
GRAPH_FEATURES = (
    "graph_degree",
    "graph_supported",
    "graph_mean",
    "graph_max",
    "placebo_mean",
    "placebo_max",
)


def source_graph(path):
    shards = sorted((path / "impressions").glob("*.parquet"))
    users = (
        pl.scan_parquet(shards)
        .select(
            "feed_id",
            "timestamp",
            "user_id",
            pl.col(HISTORY_ID, HISTORY_CATEGORY).list.head(128),
        )
        .filter(pl.col("user_id") > 0)
        .sort("timestamp", "feed_id")
        .unique("user_id", keep="first", maintain_order=True)
        .collect()
        .with_row_index("user_index")
    )
    rows = (
        users.select("user_index", HISTORY_ID, HISTORY_CATEGORY)
        .explode(HISTORY_ID, HISTORY_CATEGORY)
        .filter(pl.col(HISTORY_ID) > 0)
        .unique(subset=["user_index", HISTORY_ID], keep="first", maintain_order=True)
    )
    nodes = (
        rows.group_by(HISTORY_ID)
        .agg(pl.len().alias("degree"), pl.col(HISTORY_CATEGORY).first())
        .filter(pl.col("degree") >= 2)
        .sort(HISTORY_ID)
        .with_row_index("item_index")
    )
    edges = rows.select("user_index", HISTORY_ID).join(
        nodes.select(HISTORY_ID, "item_index"),
        on=HISTORY_ID,
        how="inner",
        validate="m:1",
    )
    u = edges["user_index"].to_numpy()
    i = edges["item_index"].to_numpy()
    nodes_degree = nodes["degree"].to_numpy()
    user_degree = np.bincount(u, minlength=len(users))
    weight = 1 / np.sqrt(user_degree[u].astype(np.float32) * nodes_degree[i])
    matrix = csr_matrix(
        (weight.astype(np.float32), (u, i)), shape=(len(users), len(nodes))
    )
    summary = {
        "shards": len(shards),
        "known_users": len(users),
        "edges_before_filtering": len(rows),
        "edges_in_graph": matrix.nnz,
        "nodes_with_two_or_more_users": len(nodes),
        "latest_source_timestamp": users["timestamp"].max(),
    }
    return matrix, nodes, summary


def normalized(rows):
    length = np.linalg.norm(rows, axis=-1, keepdims=True)
    return rows / np.maximum(length, 1e-9)


def graph_factors(matrix, nodes):
    rank = 48
    levels = np.empty((len(nodes), rank), dtype=np.float32)
    rng = np.random.default_rng(492)
    rng.standard_normal(levels.shape, dtype=np.float32, out=levels)
    for _ in range(3):
        users, _ = np.linalg.qr(matrix @ levels, mode="reduced")
        levels = matrix.T @ users
    s, directions = np.linalg.eigh(levels.T @ levels)
    stretched = (levels @ directions) / np.maximum(s.clip(0) ** 0.25, 1e-8)
    category = nodes[HISTORY_CATEGORY].fill_null(0).to_numpy()
    degree = nodes["degree"].to_numpy()
    for cat in np.unique(category):
        mask = category == cat
        stretched[mask] -= stretched[mask].mean(0)
    factors = normalized(stretched)
    frequency_group = np.floor(np.log2(degree)).astype(np.int32)
    strata = category.astype(np.int32) * 32 + frequency_group
    permutation = np.arange(len(nodes), dtype=np.int32)
    for stratum in np.unique(strata):
        indices = np.flatnonzero(strata == stratum)
        permutation[indices] = rng.permutation(indices)
    return (
        factors,
        factors[permutation],
        float(np.mean(permutation != np.arange(len(factors)))),
    )


def lookup(sorted_ids, ids):
    values = np.asarray(ids, dtype=np.int32)
    position = np.searchsorted(sorted_ids, values).clip(max=len(sorted_ids) - 1)
    return np.where(sorted_ids[position] == values, position, -1)


def evaluate_features(root, nodes, real, shuffled, has_labels, source_time):
    requested = (*KEYS, "user_id", "timestamp", pl.col(HISTORY_ID).list.head(32))
    if has_labels:
        requested = (*requested, "target")
    frame = (
        pl.scan_parquet(sorted((root / "impressions").glob("*.parquet")))
        .select(requested)
        .sort("feed_id")
        .collect()
    )
    if frame["timestamp"].min() <= source_time:
        raise ValueError("Graph snapshot must precede evaluation")
    node_ids = nodes[HISTORY_ID].to_numpy()
    degree = nodes["degree"].to_numpy()
    w = np.exp2(-np.arange(32, dtype=np.float32) / 8)
    output = []
    for feed, items, user, timestamp, history, *label in frame.iter_rows():
        ii = lookup(node_ids, items)
        jj = lookup(node_ids, history)
        candidate_seen = ii >= 0
        history_seen = jj >= 0
        shares_context = candidate_seen & history_seen.any()
        row = {
            "feed_id": np.full(len(items), feed, dtype=np.int32),
            "item_id": np.asarray(items, dtype=np.int32),
            "user_id": np.full(len(items), user, dtype=np.int32),
            "timestamp": np.full(len(items), timestamp, dtype=np.int32),
            "graph_degree": np.where(candidate_seen, degree[ii], 0).astype(np.int32),
            "graph_supported": shares_context,
        }
        if has_labels:
            row["target"] = np.asarray(label[0], dtype=np.int8)
            for factors, prefix in ((real, "graph"), (shuffled, "placebo")):
                m = np.zeros(len(items), dtype=np.float32)
                top = np.zeros(len(items), dtype=np.float32)
                if shares_context.any():
                    target = factors[ii[candidate_seen]]
                    prior = factors[jj[history_seen]]
                    context = normalized(
                        (prior * w[: len(jj)][history_seen, None]).sum(0)
                    )
                    m[candidate_seen] = target @ context
                    top[candidate_seen] = (target @ prior.T).max(1)
                row[f"{prefix}_mean"], row[f"{prefix}_max"] = m, top
        output.append(pl.DataFrame(row))
    return pl.concat(output).sort(KEYS)


def coverage(frame):
    return {
        "rows": len(frame),
        "with_degree_two_or_more": (frame["graph_degree"] >= 2).mean(),
        "graph_supported": frame["graph_supported"].mean(),
        "feeds_with_any_graph_supported_item": frame.group_by("feed_id")
        .agg(pl.col("graph_supported").any())["graph_supported"]
        .mean(),
    }


def compare_arms(table):
    fit = table.filter(pl.col("timestamp") <= FIT_END)
    val = table.filter(pl.col("timestamp") > FIT_END)
    xf, _, fit_starts, fit_counts = design(fit, True, GRAPH_FEATURES)
    xv, mean, starts, counts = design(val, False, GRAPH_FEATURES)
    feed, item = (val[name].to_numpy() for name in KEYS)
    base = list(range(7))
    variants = {
        "support_control": base,
        "graph": base + [7, 8],
        "permuted_graph": base + [9, 10],
    }
    predictions = {"r02": ordinal(feed, item, mean)}
    fixed = val["graph_mean"].to_numpy()
    extra_rank = np.concatenate(
        [rankdata(fixed[s : s + n]) for s, n in zip(starts, counts)]
    )
    predictions["blend05_graph"] = ordinal(feed, item, 0.95 * mean + 0.05 * extra_rank)
    expected = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(KEYS)
    np.testing.assert_array_equal(predictions["r02"], expected["score"].to_numpy())
    for name, cols in variants.items():
        w = fit_logit(xf[:, cols], fit_starts, fit_counts, fit["target"].to_numpy())
        predictions[name] = ordinal(feed, item, xv[:, cols] @ w)
    y = val["target"].to_numpy()
    user = val["user_id"].to_numpy()[starts]
    clusters = np.where(user > 0, user, -feed[starts].astype(np.int64) - 1)
    tune = val["timestamp"].to_numpy()[starts] <= TUNE_END
    ndcg = {
        name: per_feed_ndcg(feed, y, ranks)[1] for name, ranks in predictions.items()
    }
    result = {}
    for name, mask, cond in (
        ("early", tune, pl.col("timestamp") <= TUNE_END),
        ("late", ~tune, pl.col("timestamp") > TUNE_END),
    ):
        result[name] = {
            "coverage": coverage(val.filter(cond)),
            "ndcg": {
                variant: float(values[mask].mean()) for variant, values in ndcg.items()
            },
            "paired": {
                f"{variant}_vs_{control}": paired_statistics(
                    (ndcg[variant] - ndcg[control])[mask], clusters[mask]
                )
                for variant, control in (
                    ("graph", "r02"),
                    ("graph", "support_control"),
                    ("graph", "permuted_graph"),
                    ("blend05_graph", "r02"),
                )
            },
        }
    return result


if __name__ == "__main__":
    graph, nodes, info = source_graph(TRAIN)
    print(json.dumps(info), flush=True)
    real, permuted, share = graph_factors(graph, nodes)
    del graph
    table = evaluate_features(
        VAL, nodes, real, permuted, True, info["latest_source_timestamp"]
    )
    print(
        json.dumps({"all_val": coverage(table), "shuffled_node_fraction": share}),
        flush=True,
    )
    results = compare_arms(table)
    test = evaluate_features(
        TEST, nodes, real, permuted, False, info["latest_source_timestamp"]
    )
    payload = {
        "graph": info,
        "fraction_of_nodes_permuted": share,
        "validation": results,
        "test_coverage": coverage(test),
    }
    (HERE / "results.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps({name: value["ndcg"] for name, value in results.items()}), flush=True
    )
