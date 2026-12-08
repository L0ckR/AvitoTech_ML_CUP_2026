"""Learn train-only co-exposure factors and link them to a buyer's earlier actions."""
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.sparse import coo_matrix


HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-large-coaudience")
RAW_VAL = Path("/tmp/avito-model-plan/real_val")
RAW_TRAIN = Path("/tmp/avito-ml-cup-2026/neural-raw/train")
ROSTER = Path("/tmp/avito-expand120-20261120/raw-inventory.json")
SEED = 202611201
DIM = 32
HEAD = 131072


def embeddings(root):
    p = root if (root / "data.meta").exists() else root / "item_embeddings"
    specs = json.loads((p / "data.meta").read_text())
    return np.memmap(p / "data.memmap", mode="r", dtype=np.int8, shape=tuple(specs["shape"]))


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-7)


def incidence(feeds, cols, nfeeds, width):
    use = cols >= 0
    graph = coo_matrix((np.ones(use.sum(), np.float32), (feeds[use], cols[use])),
                       shape=(nfeeds, width)).tocsr()
    graph.data.fill(1)
    return graph


def main():
    WORK.mkdir(exist_ok=True)
    files = list(json.loads(ROSTER.read_text()).values())
    assert len(files) == 128
    val = pl.read_parquet(str(RAW_VAL / "impressions/*.parquet"),
                          columns=["feed_id", "timestamp", "user_id", "item_id", "history__item_id"])
    users = val["user_id"].filter(val["user_id"] > 0).unique()
    source = (pl.scan_parquet(files).filter(~pl.col("user_id").is_in(users.implode()))
              .select("feed_id", "timestamp", "item_id", "item_id__embedding_idx").collect())
    assert source["timestamp"].max() < val["timestamp"].min()
    assert source["feed_id"].n_unique() == len(source)
    query_ids = np.unique(np.concatenate([val[c].explode().drop_nulls().to_numpy()
                                          for c in ("item_id", "history__item_id")]))
    query_ids = query_ids[query_ids > 0]
    lens = source["item_id"].list.len().to_numpy()
    ids = source["item_id"].explode().to_numpy()
    row = np.repeat(np.arange(len(source), dtype=np.int32), lens)
    degree = np.bincount(ids).astype(np.int32)
    degree[0] = 0
    head = np.argpartition(degree, -HEAD)[-HEAD:]
    # Stabilize the ties at the minimum frequency.
    threshold = degree[head].min()
    head = np.flatnonzero(degree > threshold)
    head = np.sort(np.r_[head, np.flatnonzero(degree == threshold)[:HEAD - len(head)]]).astype(np.int32)
    width = max(int(ids.max()), int(query_ids.max())) + 1
    index = np.full(width, -1, dtype=np.int32)
    index[head] = np.arange(HEAD, dtype=np.int32)
    exposure = incidence(row, index[ids], len(source), HEAD)
    row_scale = np.maximum(np.diff(exposure.indptr), 1).astype(np.float32) ** -0.5
    col_scale = np.maximum(np.asarray(exposure.sum(axis=0)).ravel(), 1) ** -0.5
    exposure.data *= np.repeat(row_scale, np.diff(exposure.indptr)) * col_scale[exposure.indices]
    rng = np.random.default_rng(SEED)
    sketch = rng.normal(size=(HEAD, DIM + 9)).astype(np.float32)
    for _ in range(3):
        basis, _ = np.linalg.qr(exposure @ sketch, mode="reduced")
        sketch, _ = np.linalg.qr(exposure.T @ basis, mode="reduced")
    projected = exposure @ sketch
    eigenvalues, rotation = np.linalg.eigh(projected.T @ projected)
    feed_factors = unit(projected @ rotation[:, -DIM-1:-1])
    feed_factors[np.diff(exposure.indptr) == 0] = 0
    print("Factorized", exposure.shape, exposure.nnz, flush=True)
    # Only compute the fold-in for ids we need. Each column is independent of all other requested ids.
    union = np.union1d(head, query_ids)
    index.fill(-1)
    index[union] = np.arange(len(union), dtype=np.int32)
    sources = incidence(row, index[ids], len(source), len(union)).T.tocsr()
    counts = np.diff(sources.indptr)
    factor = (sources @ feed_factors) / np.maximum(counts, 1).astype(np.float32)[:, None]
    # Learn the cold-item projection exclusively with production embeddings and production factors.
    indexes = source["item_id__embedding_idx"].explode().to_numpy()
    head_indexes = np.full(len(union), -1, np.int32)
    for start in range(0, len(ids), 500000):
        locations = index[ids[start:start + 500000]]
        chunk = indexes[start:start + 500000]
        use = (locations >= 0) & (chunk >= 0)
        head_indexes[locations[use]] = chunk[use]
    head_ix = np.searchsorted(union, head)
    head_ix = head_ix[head_indexes[head_ix] >= 0]
    x = unit(embeddings(RAW_TRAIN)[head_indexes[head_ix]].astype(np.float32))
    x = np.column_stack((x, np.ones(len(x), dtype=np.float32)))
    ridge = np.linalg.solve(x.T @ x + np.eye(x.shape[1], dtype=np.float32) * 4, x.T @ factor[head_ix])
    qi = np.searchsorted(union, query_ids)
    np.savez(WORK / "factors.npz", ids=query_ids, counts=counts[qi], factors=factor[qi], ridge=ridge)
    record = {"production_shards": len(files), "production_feeds": len(source), "production_candidates": len(ids),
              "last_production_timestamp": int(source["timestamp"].max()), "first_eval_timestamp": int(val["timestamp"].min()),
              "head_items": len(head), "head_min_impressions": int(threshold), "head_edges": int(exposure.nnz),
              "dimensions": DIM, "query_ids": len(query_ids), "with_two_exposures": int((counts[qi] >= 2).sum()),
              "content_projection_examples": len(x), "largest_eigenvalues": eigenvalues[-4:].tolist()}
    (HERE / "graph.json").write_text(json.dumps(record, indent=2) + "\n")
    print(record, flush=True)


if __name__ == "__main__":
    main()
