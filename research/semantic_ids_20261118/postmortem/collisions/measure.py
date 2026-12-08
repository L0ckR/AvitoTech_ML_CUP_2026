"""Measure same-feed SID collisions on the two randomized evaluation slices."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
SID = HERE.parents[1]
sys.path.insert(0, str(SID))
from quantize import encode, load_vectors

FIT_END = 1790110848
TUNE_END = 1790233728


def summarize(rows, mixed_sizes):
    fields = (
        "candidates", "covered_candidates", "positives", "covered_positives",
        "positives_with_same_code_negative", "positives_with_unique_code",
        "mixed_groups", "same_code_positive_negative_pairs",
    )
    totals = {name: sum(r[name] for r in rows) for name in fields}
    mixed = sum(r["mixed_groups"] > 0 for r in rows)
    totals.update(
        feeds=len(rows),
        feeds_with_covered_positive=sum(r["covered_positives"] > 0 for r in rows),
        feeds_with_mixed_group=mixed,
        fraction_all_feeds_with_mixed_group=mixed / len(rows),
        fraction_covered_positives_with_same_code_negative=(
            totals["positives_with_same_code_negative"] / totals["covered_positives"]
        ),
        median_mixed_group_size=(float(np.median(mixed_sizes)) if mixed_sizes else None),
    )
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--codebooks", type=Path, default=SID / "codebooks.npz")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    with np.load(args.codebooks) as archive:
        books = archive["first"], archive["second"]
    codes = encode(load_vectors(args.validation), books)
    files = sorted((args.validation / "impressions").glob("*.parquet"))
    rows = (pl.scan_parquet(files).filter(pl.col("timestamp") > FIT_END)
            .select("feed_id", "timestamp", "item_id", "item_id__embedding_idx", "target")
            .sort("feed_id").collect())
    if rows["feed_id"].n_unique() != rows.height:
        raise ValueError("Expected one input row per evaluation feed")
    per_feed = []
    slices = ("tune", "late")
    levels = ("coarse", "full")
    mixed_sizes = {(s, level): [] for s in slices for level in levels}
    for feed, timestamp, items, indices, targets in rows.iter_rows():
        split = "tune" if timestamp <= TUNE_END else "late"
        indices = np.asarray(indices, dtype=np.int64)
        y = np.asarray(targets)
        if (len(items) != len(y) or len(items) != len(indices) or len(set(items)) != len(items)
                or not np.isin(y, [0, 1]).all() or (indices >= len(codes)).any()):
            raise ValueError(f"Invalid item keys, targets or vector indices for feed {feed}")
        available = indices >= 0
        pair = codes[indices[available]]
        known = (pair >= 0).all(axis=1)
        pair, known_y = pair[known], y[available][known]
        for level, labels in zip(levels, (pair[:, 0], pair[:, 0] * len(books[1]) + pair[:, 1])):
            _, inverse, n = np.unique(labels, return_inverse=True, return_counts=True)
            p = np.bincount(inverse[known_y == 1], minlength=len(n))
            neg = n - p
            mixed = (p > 0) & (neg > 0)
            mixed_sizes[split, level].extend(n[mixed].tolist())
            per_feed.append(dict(
                feed_id=feed, split=split, level=level,
                candidates=len(y), covered_candidates=len(pair), positives=int(y.sum()),
                covered_positives=int(p.sum()), positives_with_same_code_negative=int(p[mixed].sum()),
                positives_with_unique_code=int(p[n == 1].sum()), mixed_groups=int(mixed.sum()),
                same_code_positive_negative_pairs=int((p * neg).sum()),
                median_mixed_group_size=float(np.median(n[mixed])) if mixed.any() else None,
            ))
    results = {}
    for split in ("combined", *slices):
        results[split] = {}
        for level in levels:
            chosen = [r for r in per_feed if r["level"] == level and split in ("combined", r["split"])]
            sizes = [n for s in slices if split in ("combined", s) for n in mixed_sizes[s, level]]
            results[split][level] = summarize(chosen, sizes)
    args.output.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(per_feed).write_parquet(args.output / "per_feed.parquet", compression="zstd")
    report = {
        "fit_end_exclusive": FIT_END, "tune_end_inclusive": TUNE_END,
        "codebook_sha256": hashlib.sha256(args.codebooks.read_bytes()).hexdigest(),
        "input_parquet_files": len(files), "results": results,
    }
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
