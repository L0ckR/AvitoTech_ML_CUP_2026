"""Factor observed pre-display buyer–item measurements on older slates only."""
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.sparse import coo_matrix, hstack

from ..market.graph import RAW_TRAIN, RAW_VAL, ROSTER, embeddings, unit


WORK = Path("/tmp/avito-factor-signatures")
HERE = Path(__file__).resolve().parent
HEAD = 131072
DIM = 20


def center(source, counts):
    # Remove the user's baseline for that category, shrinking small groups to their feed mean.
    residual = np.empty((int(counts.sum()), 2), np.float32)
    offset = 0
    for start in range(0, len(source), 8192):
        part = source.slice(start, 8192)
        ns = counts[start:start + len(part)]
        row = np.repeat(np.arange(len(part)), ns)
        cat = part["category_id"].explode().to_numpy()
        group = row * 128 + cat
        size = np.bincount(group)
        for j, field in enumerate(("f1", "f2")):
            v = part[field].explode().to_numpy()
            mean = np.bincount(row, weights=v) / ns
            cat_sum = np.bincount(group, weights=v)
            pred = (cat_sum[group] + 4 * mean[row]) / (size[group] + 4)
            residual[offset:offset + len(row), j] = v - pred
        offset += len(row)
    return residual


def main():
    WORK.mkdir(exist_ok=True)
    val = pl.read_parquet(str(RAW_VAL / "impressions/*.parquet"), columns=["user_id","timestamp","item_id"])
    query = np.unique(val["item_id"].explode().to_numpy())
    known = val["user_id"].filter(val["user_id"] > 0).unique()
    files = list(json.loads(ROSTER.read_text()).values())
    source = (pl.scan_parquet(files).filter(~pl.col("user_id").is_in(known.implode()))
              .select("timestamp","feed_id","category_id","item_id","item_id__embedding_idx","f1","f2").collect())
    assert source["feed_id"].n_unique() == len(source) and source["timestamp"].max() < val["timestamp"].min()
    ids = source["item_id"].explode().to_numpy()
    counts = source["item_id"].list.len().to_numpy().astype(np.int64)
    rows = np.repeat(np.arange(len(source), dtype=np.int32), counts)
    degree = np.bincount(ids)
    degree[0] = 0
    threshold = np.partition(degree, -HEAD)[-HEAD]
    head = np.flatnonzero(degree > threshold)
    head = np.sort(np.r_[head, np.flatnonzero(degree == threshold)[:HEAD-len(head)]])
    index = np.full(max(int(query.max()), len(degree)-1) + 1, -1, np.int32)
    index[head] = np.arange(len(head))
    cols = index[ids]
    hit = cols >= 0
    residual = center(source, counts)
    print("Residualized", residual.shape, flush=True)
    scale = (np.maximum(np.bincount(rows[hit], minlength=len(source)), 1)[rows[hit]] *
             degree[ids[hit]]).astype(np.float32) ** -.5
    mats = [coo_matrix((residual[hit, j] * scale, (rows[hit], cols[hit])), shape=(len(source), HEAD)).tocsr()
            for j in range(2)]
    graph = hstack(mats, format="csr")
    del mats
    rng = np.random.default_rng(40271)
    sketch = rng.normal(size=(graph.shape[1], DIM + 8)).astype(np.float32)
    for _ in range(4):
        basis = np.linalg.qr(graph @ sketch, mode="reduced")[0]
        sketch = np.linalg.qr(graph.T @ basis, mode="reduced")[0]
    projected = graph @ sketch
    vals, rotation = np.linalg.eigh(projected.T @ projected)
    # Whiten the buyer coordinates to keep both numerical channels in their original units.
    feed = projected @ rotation[:, -DIM:]
    feed /= np.sqrt(np.mean(feed ** 2, axis=0)).clip(1e-6)
    del projected, basis, graph
    union = np.union1d(head, query)
    index.fill(-1)
    index[union] = np.arange(len(union))
    cols = index[ids]
    hit = cols >= 0
    degree_union = np.bincount(cols[hit], minlength=len(union)).astype(np.int32)
    parts = []
    for j in range(2):
        m = coo_matrix((residual[hit, j], (cols[hit],rows[hit])),
                        shape=(len(union),len(source))).tocsr()
        parts.append((m @ feed) / np.maximum(degree_union,1).astype(np.float32)[:,None])
        del m
    factors = np.column_stack(parts)
    # Fit the cold projection exclusively on production ids and their production vectors.
    embed_idx = source["item_id__embedding_idx"].explode().to_numpy()
    idx = np.full(len(union), -1, np.int32)
    for start in range(0,len(ids),500000):
        loc, ix = cols[start:start+500000],embed_idx[start:start+500000]
        use = (loc >= 0) & (ix >= 0)
        idx[loc[use]] = ix[use]
    h = np.searchsorted(union,head)
    h = h[idx[h] >= 0]
    x = unit(embeddings(RAW_TRAIN)[idx[h]].astype(np.float32))
    x = np.column_stack((x,np.ones(len(h),np.float32)))
    ridge = np.linalg.solve(x.T @ x + 5 * np.eye(x.shape[1],dtype=np.float32), x.T @ factors[h])
    ix = np.searchsorted(union, query)
    np.savez(WORK / "model.npz", ids=query, counts=degree_union[ix], factors=factors[ix], ridge=ridge)
    report = {"shards":len(files),"train_feeds":len(source),"train_candidates":len(ids),
              "train_max_timestamp":source["timestamp"].max(),"val_min_timestamp":val["timestamp"].min(),
              "head":len(head),"head_min_frequency":int(threshold),"fit_edges":int(scale.size),
              "factor_dimensions":DIM,"top_eigenvalues":vals[-6:].tolist(),"cold_projection_items":len(h)}
    (HERE / "build.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
