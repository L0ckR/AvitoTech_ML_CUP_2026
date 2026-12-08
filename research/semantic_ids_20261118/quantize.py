"""Train-only residual k-means and split-local encoding of released Avito item vectors."""
import json
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
TRAIN = Path("/tmp/avito-ml-cup-2026/neural-raw/train")
K = 64


def load_vectors(root):
    root = Path(root)
    directory = root / "item_embeddings" if (root / "item_embeddings").is_dir() else root
    meta = json.loads((directory / "data.meta").read_text())
    return np.memmap(directory / "data.memmap", mode="r", dtype=meta["dtype"], shape=tuple(meta["shape"]))


def unit(vectors):
    x = np.asarray(vectors, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def assign(values, centers):
    return np.argmax(2 * (values @ centers.T) - np.sum(centers**2, axis=1), axis=1)


def fit_book(x, rng):
    centers = x[rng.choice(len(x), K, replace=False)].copy()
    for _ in range(15):
        codes = assign(x, centers)
        counts = np.bincount(codes, minlength=K)
        sums = np.zeros_like(centers, dtype=np.float64)
        np.add.at(sums, codes, x)
        ok = counts > 0
        centers[ok] = sums[ok] / counts[ok, None]
    return centers


def encode(vectors, books):
    out = np.empty((len(vectors), 2), dtype=np.int16)
    for start in range(0, len(vectors), 16384):
        end = min(start + 16384, len(vectors))
        x = unit(vectors[start:end])
        missing = ~x.any(axis=1)
        for level, book in enumerate(books):
            code = assign(x, book)
            out[start:end, level] = code
            x -= book[code]
        out[start:end][missing] = -1
    return out


def main():
    parts = sorted((TRAIN / "impressions").glob("*.parquet"))
    if len(parts) != 16:
        raise ValueError("Expected the original 16 local train shards")
    ids = (pl.scan_parquet(parts).select(pl.col("item_id__embedding_idx").explode().alias("ix"))
           .filter(pl.col("ix") >= 0).unique().sort("ix").collect()["ix"].to_numpy())
    rng = np.random.default_rng(17540)
    selected = np.sort(rng.choice(ids, 65536, replace=False))
    x = unit(load_vectors(TRAIN)[selected])
    x = x[x.any(axis=1)]
    first = fit_book(x, rng)
    residual = x - first[assign(x, first)]
    second = fit_book(residual, rng)
    np.savez(HERE / "codebooks.npz", first=first, second=second)
    after = residual - second[assign(residual, second)]
    report = {"parts": [p.name for p in parts], "unique_production_candidate_vector_indices": len(ids),
              "training_vectors": len(x), "mean_squared_norm": [float(np.square(v).sum(axis=1).mean()) for v in (x,residual,after)]}
    (HERE / "quantizer.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
