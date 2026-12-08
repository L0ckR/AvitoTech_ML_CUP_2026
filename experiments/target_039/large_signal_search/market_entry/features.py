"""Measure a query's earlier observed peers, holding geometry fixed in placebo."""

import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import polars as pl

from .data import HERE, INDEX, KEYS, PRODUCTION, RAW_VAL, WORK
from ..market.graph import RAW_TRAIN, embeddings

TABLES = 3
BITS = 16
SEED = 68111
TRAJECTORY = ["entry", "quiet", "reentry", "late_share", "sustained", "last_age"]
SUPPORT = ["near_n", "max_cos", "mean_cos", "log_shows", "days", "near91_n"]
NAMES = [*SUPPORT, *TRAJECTORY, *(f"shuffled_{n}" for n in TRAJECTORY), "capped_tables"]
META = ["feed_id", "user_id", "timestamp"]
ITEM = [*KEYS, INDEX]


def projections(vectors, indexes, center, projection, path):
    hashes = np.zeros((len(indexes), TABLES), dtype=np.uint32)
    bit_patterns = (1 << np.arange(BITS, dtype=np.uint32))
    with path.open("wb") as stream:
        for start in range(0, len(indexes), 32768):
            rows = slice(start, start + 32768)
            ix = indexes[rows]
            valid = ix >= 0
            raw = vectors[np.maximum(ix, 0)].copy()
            raw[~valid] = 0
            raw.tofile(stream)
            similarity = (raw.astype(np.float32) - center) @ projection
            hashes[rows] = (similarity.reshape(-1, TABLES, BITS) > 0) @ bit_patterns
    return hashes


def placebo(bank, codes):
    count = bank["n"].to_numpy()
    mask = bank["mask"].to_numpy()
    day_lut = np.array([n.bit_count() for n in range(1024)])
    keys = (((bank["category_id"].to_numpy().astype(np.uint64) * 32 + (codes[:, 0] >> 11))
             * 32 + np.floor(np.log2(count)).astype(np.uint64)) * 16 + day_lut[mask]).astype(np.uint64)
    rng = np.random.default_rng(SEED)
    order = np.lexsort((rng.random(len(keys)), keys))
    sorted_keys = keys[order]
    boundary = np.r_[0, np.flatnonzero(np.diff(sorted_keys)) + 1, len(order)]
    source = np.roll(order, -1)
    source[boundary[1:] - 1] = order[boundary[:-1]]
    permutation = np.empty_like(order)
    permutation[order] = source
    np.testing.assert_array_equal(day_lut[mask], day_lut[mask[permutation]])
    np.testing.assert_array_equal(keys, keys[permutation])
    return mask[permutation], int(np.count_nonzero(mask != mask[permutation])), int(np.count_nonzero(permutation == np.arange(len(keys))))


def pack(work, name, frame, vectors, center, projection):
    idx = frame[INDEX].fill_null(-1).to_numpy().astype(np.int64)
    code = projections(vectors, idx, center, projection, work / f"{name}.vec")
    rows = np.zeros((len(frame), 5 + TABLES), dtype=np.uint32)
    rows[:, 0] = frame["item_id"].fill_null(0).to_numpy()
    rows[:, 1] = frame["category_id"].fill_null(-1).to_numpy()
    rows[:, 5:] = code
    audit = {}
    if name == "bank":
        rows[:, 2] = frame["n"].to_numpy()
        rows[:, 3] = frame["mask"].to_numpy()
        rows[:, 4], changed, fixed = placebo(frame, code)
        audit = {"bank_mask_values_changed": changed, "bank_unique_stratum_no_donor": fixed}
    rows.tofile(work / f"{name}.rows")
    return audit


def raw_candidates(official):
    path = str(RAW_VAL / "impressions/*.parquet")
    if official:
        cols = [*ITEM, "target", *(f"f{i}" for i in range(1, 6))]
        return (pl.scan_parquet(path).select(*META, *cols).explode(cols).sort("feed_id", "item_id").collect())
    return pl.read_parquet(PRODUCTION).sort("feed_id", "pos", "item_id")


def stream(work, j, threads):
    d = raw_candidates(bool(j))
    queries = d.select(ITEM).unique().sort(INDEX, *KEYS)
    train = embeddings(RAW_TRAIN)
    vector = embeddings(RAW_VAL) if j else train
    bank = pl.read_parquet(work / f"bank{j}.parquet")
    rng = np.random.default_rng(SEED)
    idx = bank[INDEX].to_numpy()
    mean = train[idx[np.sort(rng.choice(len(idx), 65536, replace=False))]].mean(0).astype(np.float32)
    projection = rng.normal(size=(128, BITS * TABLES)).astype(np.float32)
    root = work / str(j)
    root.mkdir(exist_ok=True)
    audit = pack(root, "bank", bank, train, mean, projection)
    pack(root, "query", queries, vector, mean, projection)
    print(j, "hashes prepared", len(bank), len(queries), flush=True)
    exe = work / "neighbors"
    subprocess.run([exe, root], check=True, env={**os.environ, "OMP_NUM_THREADS": str(threads)})
    features = np.fromfile(root / "features.f32", dtype=np.float32).reshape(len(queries), len(NAMES))
    assert np.isfinite(features).all() and np.all(features[:, 0] >= features[:, 5])
    features = pl.DataFrame(features, schema=NAMES, orient="row")
    result = d.join(queries.hstack(features), on=ITEM, how="left", validate="m:1", maintain_order="left", nulls_equal=True)
    assert len(d) == len(result) and result["near_n"].null_count() == 0
    result.write_parquet(work / f"measured{j}.parquet")
    audit.update(query_rows=len(d), unique_query_id_cat_index=len(queries),
                 distinct_queries_with_neighbor=int((features["near_n"] > 0).sum()),
                 distinct_queries_with_cos91=int((features["near91_n"] > 0).sum()),
                 distinct_queries_with_bucket_capped=int((features["capped_tables"] > 0).sum()))
    (work / f"retrieval{j}.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(j, audit, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--stream", type=int, choices=[0, 1, 2], default=2)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    subprocess.run(["g++", "-O3", "-std=c++17", "-march=native", "-fopenmp",
                    HERE / "neighbors.cpp", "-o", args.work / "neighbors"], check=True)
    for sample in (range(2) if args.stream == 2 else [args.stream]):
        stream(args.work, sample, args.threads)
