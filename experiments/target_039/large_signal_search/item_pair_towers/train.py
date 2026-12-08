"""Fit directed content-only towers on matched exact transitions from all source shards."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from .data import HERE, WORK, RAW_TRAIN, embeddings

RANK = 48
RIDGE = 0.15
CHUNK = 24000


def unit(x):
    x = x.astype("f4")
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-8)


def fit(nshards):
    raw = embeddings(RAW_TRAIN)
    d = raw.shape[1]
    cov = np.zeros((4, d, d), "f8")
    means = np.zeros((2, d), "f8")
    counts = 0
    zero_rows = 0
    learned_indices = np.zeros(len(raw), dtype=bool)
    for k in range(nshards):
        blockfile = WORK / f"train/{k:03}.npy"
        if not (WORK / f"shards/{k:03}.json").exists():
            raise ValueError(f"Missing training shard {k}")
        blocks = np.load(blockfile, mmap_mode="r")
        rng = np.random.default_rng(917235 + k)
        for p in range(0, len(blocks), CHUNK):
            pair = blocks[p : p + CHUNK, :4]
            x1, y1, x2, y2 = [unit(raw[pair[:, j]]) for j in range(4)]
            good = (
                (np.sum(x1 * x1, axis=1) > 0.5)
                & (np.sum(y1 * y1, axis=1) > 0.5)
                & (np.sum(x2 * x2, axis=1) > 0.5)
                & (np.sum(y2 * y2, axis=1) > 0.5)
            )
            if not good.all():
                zero_rows += int((~good).sum())
                pair = pair[good]
                x1, y1, x2, y2 = (v[good] for v in (x1, y1, x2, y2))
            if not len(pair):
                continue
            learned_indices[pair.ravel()] = True
            means[0] += np.sum(x1 + x2, axis=0, dtype="f8")
            means[1] += np.sum(y1 + y2, axis=0, dtype="f8")
            dx = x1 - x2
            dy = y1 - y2
            cov[0] += dx.T @ dx
            cov[1] += dy.T @ dy
            cov[2] += dx.T @ dy
            sign = (rng.integers(2, size=len(dx), dtype="i1") * 2 - 1).astype("f4")
            cov[3] += dx.T @ (dy * sign[:, None])
            counts += len(dx)
        if (k + 1) % 16 == 0:
            print("fit", k + 1, counts, flush=True)
    means /= 2 * counts
    cov /= counts
    maps = []
    for mat in cov[:2]:
        mat = (mat + mat.T) * 0.5
        eig, vec = np.linalg.eigh(mat)
        maps.append((vec / np.sqrt(np.maximum(eig, 0) + RIDGE * np.mean(eig))) @ vec.T)
    factors = {}
    for arm, mat in [("real", cov[2]), ("sham", cov[3])]:
        u, s, v = np.linalg.svd(maps[0] @ mat @ maps[1], full_matrices=False)
        terms = s[:RANK] if arm == "real" else factors["sv_real"]
        # Equalizing spectra uses no held outcomes; only learned orientations change.
        factors["sv_" + arm] = s[:RANK]
        factors["x_" + arm] = ((maps[0] @ u[:, :RANK]) * np.sqrt(terms)).astype("f4")
        factors["y_" + arm] = ((maps[1] @ v.T[:, :RANK]) * np.sqrt(terms)).astype("f4")
    factors["means"] = means.astype("f4")
    folder = WORK / ("full" if nshards == 512 else f"pilot{nshards}")
    folder.mkdir(exist_ok=True)
    np.savez(folder / "weights.npz", **factors)
    np.save(folder / "seen-idx.npy", learned_indices)
    return dict(
        shards=nshards,
        matched_training_quadruplets=counts,
        source_directional_pairs=2 * counts,
        zero_vector_quads_removed=zero_rows,
        unique_embedding_indices=int(learned_indices.sum()),
        leading_canonical_real=factors["sv_real"][:5].tolist(),
        leading_canonical_sham=factors["sv_sham"][:5].tolist(),
    )


def project(x, model, arm, side):
    centered = x - model["means"][0 if side == "x" else 1]
    return unit(centered @ model[f"{side}_{arm}"])


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--shards", type=int, default=512)
    args = cli.parse_args()
    st = time.monotonic()
    rp = fit(args.shards)
    rp["seconds"] = time.monotonic() - st
    dest = HERE / (
        "training.json" if args.shards == 512 else f"pilot{args.shards}-training.json"
    )
    dest.write_text(json.dumps(rp, indent=2, allow_nan=False) + "\n")
    print(rp, flush=True)


if __name__ == "__main__":
    main()
